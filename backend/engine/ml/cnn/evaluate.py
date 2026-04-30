"""
Evaluation Module
Compute metrics: Accuracy, Precision, Recall, F1, Confusion Matrix
Focus on Tampered Recall (True Positive Rate)
"""

import torch
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report,
    roc_auc_score, roc_curve
)
import matplotlib.pyplot as plt
from pathlib import Path

from .model import TamperingCNN
from .config import DEVICE, BEST_MODEL_PATH

@torch.no_grad()
def evaluate_model(model, dataloader, device=DEVICE):
    """
    Evaluate model on a dataset

    Args:
        model: Trained TamperingCNN
        dataloader: DataLoader for evaluation
        device: torch.device

    Returns:
        metrics: Dictionary of evaluation metrics
        all_predictions: Array of predicted labels (0/1)
        all_probabilities: Array of raw probabilities
        all_labels: True labels
    """
    model.eval()
    model = model.to(device)

    all_probabilities = []
    all_predictions = []
    all_labels = []

    for batch_patches, batch_labels in dataloader:
        batch_patches = batch_patches.to(device)
        batch_labels = batch_labels.to(device)

        batch_size = batch_patches.shape[0]
        patches_flat = batch_patches.view(-1, 3, 64, 64)

        # Get patch predictions
        patch_outputs = model(patches_flat)
        image_outputs = patch_outputs.view(batch_size, -1).mean(dim=1)

        # Store results
        probs = image_outputs.cpu().numpy()
        preds = (image_outputs > 0.5).float().cpu().numpy()
        labels = batch_labels.cpu().numpy()

        all_probabilities.extend(probs)
        all_predictions.extend(preds)
        all_labels.extend(labels)

    # Convert to numpy arrays
    all_probabilities = np.array(all_probabilities)
    all_predictions = np.array(all_predictions, dtype=int)
    all_labels = np.array(all_labels, dtype=int)

    # Compute metrics
    accuracy = accuracy_score(all_labels, all_predictions)
    precision = precision_score(all_labels, all_predictions, zero_division=0)
    recall = recall_score(all_labels, all_predictions, zero_division=0)
    f1 = f1_score(all_labels, all_predictions, zero_division=0)

    # Most important: Tampered Recall (True Positive Rate for class 1)
    tampered_recall = recall_score(all_labels, all_predictions, pos_label=1, zero_division=0)

    # Confusion Matrix
    cm = confusion_matrix(all_labels, all_predictions)

    # ROC AUC
    auc = roc_auc_score(all_labels, all_probabilities)

    metrics = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'tampered_recall': tampered_recall,
        'auc': auc,
        'confusion_matrix': cm,
        'predictions': all_predictions,
        'probabilities': all_probabilities,
        'labels': all_labels
    }

    return metrics

def print_evaluation_report(metrics, dataset_name="Test"):
    """Print formatted evaluation report"""
    print("\n" + "=" * 60)
    print(f"EVALUATION REPORT - {dataset_name} SET")
    print("=" * 60)
    print(f"Accuracy:          {metrics['accuracy']:.4f}")
    print(f"Precision:         {metrics['precision']:.4f}")
    print(f"Recall (Overall):  {metrics['recall']:.4f}")
    print(f"F1-Score:          {metrics['f1_score']:.4f}")
    print(f"Tampered Recall:   {metrics['tampered_recall']:.4f}  [IMPORTANT]")
    print(f"ROC AUC:           {metrics['auc']:.4f}")
    print("-" * 60)

    cm = metrics['confusion_matrix']
    print("Confusion Matrix:")
    print(f"  TN: {cm[0,0]:4d}  FP: {cm[0,1]:4d}")
    print(f"  FN: {cm[1,0]:4d}  TP: {cm[1,1]:4d}")
    print("=" * 60)

def plot_metrics(history, save_path=None):
    """
    Plot training history (loss and accuracy curves)

    Args:
        history: Dictionary from train_model
        save_path: Path to save plot (optional)
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Loss plot
    axes[0].plot(history['train_loss'], label='Train Loss', marker='o')
    axes[0].plot(history['val_loss'], label='Val Loss', marker='s')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training and Validation Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Accuracy plot
    axes[1].plot(history['train_acc'], label='Train Acc', marker='o')
    axes[1].plot(history['val_acc'], label='Val Acc', marker='s')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].set_title('Training and Validation Accuracy')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Training curves saved to {save_path}")

    plt.show()

def save_classification_report(metrics, output_path):
    """Save detailed classification report to file"""
    report = classification_report(
        metrics['labels'],
        metrics['predictions'],
        target_names=['Authentic', 'Tampered'],
        output_dict=False
    )

    with open(output_path, 'w') as f:
        f.write("CNN TAMPERING DETECTION - CLASSIFICATION REPORT\n")
        f.write("=" * 60 + "\n\n")
        f.write(report)
        f.write("\n\n" + "=" * 60 + "\n")
        f.write(f"Tampered Recall (TPR): {metrics['tampered_recall']:.4f}\n")
        f.write(f"ROC AUC: {metrics['auc']:.4f}\n")

    print(f"Classification report saved to {output_path}")

if __name__ == "__main__":
    print("Evaluation module loaded successfully")
    print("Use evaluate_model() to evaluate a trained model")
