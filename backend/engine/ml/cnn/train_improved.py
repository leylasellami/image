"""
Enhanced Training Module — IMPROVED VERSION
Addresses class imbalance, smarter aggregation, threshold optimization
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from sklearn.metrics import f1_score, recall_score, precision_score, roc_auc_score
import numpy as np
import time
import logging
from tqdm import tqdm

from .dataset_loader import CASIAPatchDataset
from .model import TamperingCNN
from .utils import set_seed, setup_logger, format_time
from .config import (
    NUM_EPOCHS, LEARNING_RATE, EARLY_STOPPING_PATIENCE,
    BEST_MODEL_PATH, DEVICE, LOG_FILE,
    USE_WEIGHTED_LOSS, POS_WEIGHT, USE_BALANCED_SAMPLER,
    PATCH_AGGREGATION, TOP_K_PATCHES, OPTIMIZE_THRESHOLD,
    USE_FORENSIC_FEATURES, USE_FOCAL_LOSS, FOCAL_ALPHA, FOCAL_GAMMA
)

logger = logging.getLogger(__name__)

class FocalLoss(nn.Module):
    """
    Focal Loss — handles class imbalance by down-weighting easy examples
    FL(p_t) = -alpha * (1 - p_t)^gamma * log(p_t)
    """
    def __init__(self, alpha=0.8, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        BCE_loss = F.binary_cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-BCE_loss)  # p_t
        focal_loss = self.alpha * (1 - pt) ** self.gamma * BCE_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

class ImprovedBatchSampler:
    """
    Balanced batch sampler — ensures each batch has ~50% authentic, 50% tampered
    """
    def __init__(self, dataset, batch_size):
        self.dataset = dataset
        self.batch_size = batch_size

        # Separate indices by label
        auth_indices = [i for i, label in enumerate(dataset.labels) if label == 0]
        tam_indices = [i for i, label in enumerate(dataset.labels) if label == 1]

        self.auth_pool = auth_indices
        self.tam_pool = tam_indices
        self.half_batch = batch_size // 2

    def __iter__(self):
        # Shuffle each pool
        np.random.shuffle(self.auth_pool)
        np.random.shuffle(self.tam_pool)

        # Create batches
        batches = []
        for i in range(0, min(len(self.auth_pool), len(self.tam_pool)), self.half_batch):
            batch_indices = []
            # Add authentic
            batch_indices.extend(self.auth_pool[i:i+self.half_batch])
            # Add tampered
            batch_indices.extend(self.tam_pool[i:i+self.half_batch])
            # Shuffle within batch to prevent order bias
            np.random.shuffle(batch_indices)
            batches.append(batch_indices)

        return iter(batches)

    def __len__(self):
        return min(len(self.auth_pool), len(self.tam_pool)) // self.half_batch

def get_weighted_sampler(dataset):
    """
    Create WeightedRandomSampler — oversamples minority class (tampered)
    """
    labels = np.array(dataset.labels)
    class_counts = np.bincount(labels)  # [n_auth, n_tam]
    weights = 1. / class_counts
    sample_weights = weights[labels]

    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )
    return sampler

def patch_aggregate(patches_probs, method='max_mean'):
    """
    Aggregate patch probabilities to image-level score

    Args:
        patches_probs: tensor of shape (num_patches,) — probabilities [0,1]
        method: 'mean', 'max_mean', 'topk'

    Returns:
        score: scalar tensor
    """
    if method == 'mean':
        return patches_probs.mean()
    elif method == 'max_mean':
        # Hybrid: max + mean
        return 0.5 * patches_probs.max() + 0.5 * patches_probs.mean()
    elif method == 'topk':
        # Top-k average (k=4)
        k = min(TOP_K_PATCHES, len(patches_probs))
        topk_vals, _ = torch.topk(patches_probs, k)
        return topk_vals.mean()
    else:
        raise ValueError(f"Unknown aggregation: {method}")

def find_optimal_threshold(model, val_loader, device):
    """
    Find optimal classification threshold on validation set
    Optimizes for F1-score or tampered recall

    Returns:
        best_threshold: float
        best_metric: float
    """
    model.eval()
    all_probs = []
    all_labels = []

    with torch.no_grad():
        for batch_patches, batch_labels in val_loader:
            batch_patches = batch_patches.to(device)
            batch_labels = batch_labels.to(device)

            batch_size = batch_patches.shape[0]
            patches_flat = batch_patches.view(-1, 3, 64, 64)
            patch_outputs = model(patches_flat)
            image_outputs = patch_outputs.view(batch_size, -1).mean(dim=1)

            all_probs.extend(image_outputs.cpu().numpy())
            all_labels.extend(batch_labels.cpu().numpy())

    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)

    # Try thresholds from 0.1 to 0.9
    thresholds = np.arange(0.1, 0.91, 0.05)
    best_f1 = 0
    best_threshold = 0.5
    best_recall = 0

    for thresh in thresholds:
        preds = (all_probs >= thresh).astype(int)
        f1 = f1_score(all_labels, preds, zero_division=0)
        recall = recall_score(all_labels, preds, pos_label=1, zero_division=0)

        if f1 > best_f1:
            best_f1 = f1
            best_threshold = thresh
            best_recall = recall

    logger.info(f"Optimal threshold: {best_threshold:.3f} (F1={best_f1:.4f}, Recall={best_recall:.4f})")
    return best_threshold, best_f1

def train_epoch_improved(model, dataloader, criterion, optimizer, device):
    """Training with proper loss aggregation"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(dataloader, desc="Training", leave=False)
    for batch_patches, batch_labels in pbar:
        batch_patches = batch_patches.to(device)
        batch_labels = batch_labels.to(device)

        batch_size = batch_patches.shape[0]
        patches_flat = batch_patches.view(-1, 3, 64, 64)

        optimizer.zero_grad()
        patch_outputs = model(patches_flat)  # (B*16, 1)

        # Improved aggregation (based on config)
        image_outputs = patch_outputs.view(batch_size, -1)  # (B, 16)
        aggregated = torch.stack([
            patch_aggregate(image_outputs[i], method=PATCH_AGGREGATION)
            for i in range(batch_size)
        ]).to(device)

        loss = criterion(aggregated, batch_labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        predicted = (aggregated > 0.5).float()
        correct += (predicted == batch_labels).sum().item()
        total += batch_size

        pbar.set_postfix({'loss': f"{loss.item():.4f}"})

    epoch_loss = running_loss / len(dataloader)
    epoch_acc = correct / total
    return epoch_loss, epoch_acc

def validate_improved(model, dataloader, criterion, device):
    """Validation with improved aggregation"""
    model.eval()
    running_loss = 0.0
    all_probs = []
    all_labels = []

    with torch.no_grad():
        pbar = tqdm(dataloader, desc="Validating", leave=False)
        for batch_patches, batch_labels in pbar:
            batch_patches = batch_patches.to(device)
            batch_labels = batch_labels.to(device)

            batch_size = batch_patches.shape[0]
            patches_flat = batch_patches.view(-1, 3, 64, 64)

            patch_outputs = model(patches_flat)  # probabilities (B*16, 1)
            image_outputs = patch_outputs.view(batch_size, -1)  # (B, 16)

            # Apply aggregation (same as training)
            aggregated = torch.stack([
                patch_aggregate(image_outputs[i], method=PATCH_AGGREGATION)
                for i in range(batch_size)
            ]).to(device)

            loss = criterion(aggregated, batch_labels)
            running_loss += loss.item()

            all_probs.extend(aggregated.cpu().numpy())
            all_labels.extend(batch_labels.cpu().numpy())

    val_loss = running_loss / len(dataloader)

    # Compute accuracy with threshold 0.5 (for early stopping metric only)
    all_probs_arr = np.array(all_probs)
    all_labels_arr = np.array(all_labels)
    preds = (all_probs_arr >= 0.5).astype(int)
    val_acc = (preds == all_labels_arr).mean()

    return val_loss, val_acc, all_probs_arr, all_labels_arr

def evaluate_thresholds(probs, labels, metric='f1'):
    """Evaluate multiple thresholds"""
    from sklearn.metrics import f1_score, recall_score, precision_score

    thresholds = np.arange(0.1, 0.91, 0.05)
    results = []

    for thresh in thresholds:
        preds = (probs >= thresh).astype(int)
        f1 = f1_score(labels, preds, zero_division=0)
        recall = recall_score(labels, preds, pos_label=1, zero_division=0)
        precision = precision_score(labels, preds, zero_division=0)
        results.append({'threshold': thresh, 'f1': f1, 'recall': recall, 'precision': precision})

    # Find best for selected metric
    best = max(results, key=lambda x: x[metric])
    return best, results

def train_improved():
    """
    Main training loop with all improvements:
    - Weighted/Focal loss
    - Balanced sampler OR oversampling
    - Improved patch aggregation
    - Threshold optimization
    """
    print("="*70)
    print("IMPROVED CNN TRAINING — Class Imbalance Fix + Smart Aggregation")
    print("="*70)

    set_seed(42)
    logger = setup_logger(LOG_FILE)
    logger.info("Starting improved training pipeline")

    # ============================================
    # 1. LOAD DATA WITH BALANCING
    # ============================================
    print("\n[1/5] Loading dataset...")
    from .dataset_loader import load_dataset_paths, CASIAPatchDataset

    image_paths, labels = load_dataset_paths()

    # Split
    from sklearn.model_selection import train_test_split
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        image_paths, labels, test_size=0.15, stratify=labels, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.1765, stratify=y_train_val, random_state=42
    )  # 0.1765 * 0.85 = 0.15

    print(f"  Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

    # Create datasets
    train_dataset = CASIAPatchDataset(X_train, y_train, augment=True)
    val_dataset = CASIAPatchDataset(X_val, y_val, augment=False)
    test_dataset = CASIAPatchDataset(X_test, y_test, augment=False)

    # Apply balancing strategy
    if USE_BALANCED_SAMPLER:
        print("  Using balanced batch sampler (50/50 mix per batch)")
        train_sampler = ImprovedBatchSampler(train_dataset, batch_size=32)
        train_loader = DataLoader(
            train_dataset,
            batch_sampler=train_sampler,
            num_workers=0,
            pin_memory=False
        )
    else:
        # Use weighted sampler
        sampler = get_weighted_sampler(train_dataset)
        train_loader = DataLoader(
            train_dataset,
            batch_size=32,
            sampler=sampler,
            num_workers=0,
            pin_memory=False
        )

    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=0)

    # Analyze class distribution
    print(f"\n  Class distribution in training set:")
    train_labels = np.array(y_train)
    n_auth = (train_labels == 0).sum()
    n_tam = (train_labels == 1).sum()
    print(f"    Authentic: {n_auth} ({n_auth/len(train_labels)*100:.1f}%)")
    print(f"    Tampered:  {n_tam} ({n_tam/len(train_labels)*100:.1f}%)")

    # ============================================
    # 2. MODEL & LOSS
    # ============================================
    print("\n[2/5] Creating model...")
    model = TamperingCNN(use_forensic=USE_FORENSIC_FEATURES)
    model = model.to(DEVICE)
    print(f"    Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Loss function
    if USE_FOCAL_LOSS:
        criterion = FocalLoss(alpha=FOCAL_ALPHA, gamma=FOCAL_GAMMA)
        print(f"    Using Focal Loss (alpha={FOCAL_ALPHA}, gamma={FOCAL_GAMMA})")
    elif USE_WEIGHTED_LOSS and not USE_BALANCED_SAMPLER:
        # Compute pos_weight = n_negative / n_positive
        pos_weight_val = n_auth / n_tam if POS_WEIGHT is None else POS_WEIGHT
        pos_weight = torch.tensor([pos_weight_val], device=DEVICE)
        # Use weighted BCE (expects probabilities)
        criterion = lambda pred, target: F.binary_cross_entropy(pred, target, pos_weight=pos_weight)
        print(f"    Using weighted BCE (pos_weight={pos_weight_val:.2f})")
    else:
        # Standard BCE (balanced sampler already handles class balance)
        criterion = F.binary_cross_entropy
        print("    Using standard BCE loss")

    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)

    # ============================================
    # 3. TRAINING LOOP
    # ============================================
    print(f"\n[3/5] Training (max {NUM_EPOCHS} epochs)...")
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    best_val_loss = float('inf')
    patience_counter = 0
    start_time = time.time()

    for epoch in range(1, NUM_EPOCHS + 1):
        # Train
        model.train()
        train_loss, train_acc = train_epoch_improved(model, train_loader, criterion, optimizer, DEVICE)

        # Validate
        val_loss, val_acc, val_probs, val_labels = validate_improved(model, val_loader, criterion, DEVICE)

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)

        print(f"  Epoch {epoch:02d}: Train L={train_loss:.4f} A={train_acc:.4f} | "
              f"Val L={val_loss:.4f} A={val_acc:.4f}")

        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'val_loss': val_loss,
                'val_probs': val_probs,
                'val_labels': val_labels
            }, BEST_MODEL_PATH)
            logger.info(f"  [BEST] Model saved (val_loss={val_loss:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= EARLY_STOPPING_PATIENCE:
                print(f"  Early stopping after {epoch} epochs")
                break

    training_time = time.time() - start_time
    print(f"\n    Training time: {format_time(training_time)}")

    # ============================================
    # 4. THRESHOLD OPTIMIZATION
    # ============================================
    print(f"\n[4/5] Finding optimal threshold...")
    checkpoint = torch.load(BEST_MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])

    # Use validation predictions from best epoch
    best_val_probs = checkpoint['val_probs']
    best_val_labels = checkpoint['val_labels']

    best_thresh, best_metrics = evaluate_thresholds(best_val_probs, best_val_labels, metric='f1')
    print(f"    Best threshold: {best_thresh:.3f} (F1={best_metrics['f1']:.4f}, Recall={best_metrics['recall']:.4f})")

    # Save threshold
    threshold_path = Path(LOG_FILE).parent.parent / "optimal_threshold.txt"
    with open(threshold_path, 'w') as f:
        f.write(str(best_thresh))
    print(f"    Threshold saved to {threshold_path}")

    # ============================================
    # 5. FINAL EVALUATION
    # ============================================
    print(f"\n[5/5] Final evaluation on test set...")

    # Evaluate on test set with optimal threshold
    model.eval()
    test_probs = []
    test_labels = []

    with torch.no_grad():
        for batch_patches, batch_labels in test_loader:
            batch_patches = batch_patches.to(DEVICE)
            batch_labels = batch_labels.to(DEVICE)

            batch_size = batch_patches.shape[0]
            patches_flat = batch_patches.view(-1, 3, 64, 64)
            patch_outputs = model(patches_flat)
            image_outputs = patch_outputs.view(batch_size, -1)  # (B, 16)

            # Aggregate using same method as training
            aggregated = torch.stack([
                patch_aggregate(image_outputs[i], method=PATCH_AGGREGATION)
                for i in range(batch_size)
            ]).cpu().numpy()

            test_probs.extend(aggregated)
            test_labels.extend(batch_labels.cpu().numpy())

    test_probs = np.array(test_probs)
    test_labels = np.array(test_labels)
    test_preds = (test_probs >= best_thresh).astype(int)

    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score

    accuracy = accuracy_score(test_labels, test_preds)
    precision = precision_score(test_labels, test_preds, zero_division=0)
    recall = recall_score(test_labels, test_preds, zero_division=0)
    f1 = f1_score(test_labels, test_preds, zero_division=0)
    tampered_recall = recall_score(test_labels, test_preds, pos_label=1, zero_division=0)
    auc = roc_auc_score(test_labels, test_probs)
    cm = confusion_matrix(test_labels, test_preds)

    print("\n" + "="*60)
    print("FINAL TEST METRICS (Improved Model)")
    print("="*60)
    print(f"Accuracy:          {accuracy:.4f}")
    print(f"Precision:         {precision:.4f}")
    print(f"Recall:            {recall:.4f}")
    print(f"F1-Score:          {f1:.4f}")
    print(f"Tampered Recall:   {tampered_recall:.4f}  [IMPROVED]")
    print(f"ROC AUC:           {auc:.4f}")
    print(f"Optimal Threshold: {best_thresh:.3f}")
    print("-"*60)
    print("Confusion Matrix:")
    print(f"  TN: {cm[0,0]:4d}  FP: {cm[0,1]:4d}")
    print(f"  FN: {cm[1,0]:4d}  TP: {cm[1,1]:4d}")
    print("="*60)

    # Save results
    results_path = Path(LOG_FILE).parent / "improved_results.txt"
    with open(results_path, 'w') as f:
        f.write("IMPROVED CNN TRAINING RESULTS\n")
        f.write("="*60 + "\n\n")
        f.write(f"Accuracy:          {accuracy:.4f}\n")
        f.write(f"Precision:         {precision:.4f}\n")
        f.write(f"Recall:            {recall:.4f}\n")
        f.write(f"F1-Score:          {f1:.4f}\n")
        f.write(f"Tampered Recall:   {tampered_recall:.4f}\n")
        f.write(f"ROC AUC:           {auc:.4f}\n")
        f.write(f"Optimal Threshold: {best_thresh:.3f}\n\n")
        f.write("Confusion Matrix:\n")
        f.write(f"  TN: {cm[0,0]}  FP: {cm[0,1]}\n")
        f.write(f"  FN: {cm[1,0]}  TP: {cm[1,1]}\n")

    print(f"\nResults saved to {results_path}")

    # Save improved model
    final_model_path = Path(BEST_MODEL_PATH).parent / "cnn_model_improved.pth"
    torch.save({
        'model_state_dict': model.state_dict(),
        'threshold': best_thresh,
        'metrics': {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'tampered_recall': tampered_recall,
            'auc': auc
        },
        'training_time': training_time
    }, final_model_path)
    print(f"Improved model saved to {final_model_path}")

    return {
        'model': model,
        'threshold': best_thresh,
        'metrics': {
            'accuracy': accuracy,
            'precision': precision,
            'tampered_recall': tampered_recall,
            'f1': f1,
            'auc': auc
        }
    }

if __name__ == "__main__":
    results = train_improved()
    print(f"\nFinal Tampered Recall: {results['metrics']['tampered_recall']:.4f}")
