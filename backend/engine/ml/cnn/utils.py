"""
Utility Functions
Helper functions for training, logging, and visualization
"""

import torch
import random
import numpy as np
import logging
from pathlib import Path
from datetime import datetime
import time

def set_seed(seed: int = 42):
    """Set random seeds for full reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def get_device():
    """Get best available device"""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"[OK] GPU Available: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("[OK] Using CPU")
    return device

def save_checkpoint(model, optimizer, epoch, loss, path):
    """Save training checkpoint"""
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
    }, path)

def load_checkpoint(model, optimizer, path, device='cpu'):
    """Load training checkpoint"""
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    return model, optimizer, checkpoint['epoch'], checkpoint['loss']

def create_experiment_dir(base_dir="experiments"):
    """Create timestamped experiment directory"""
    base = Path(base_dir)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_dir = base / f"experiment_{timestamp}"
    exp_dir.mkdir(parents=True, exist_ok=True)
    return exp_dir

def setup_logger(log_file, name="cnn"):
    """Configure logging to file and console"""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    # Clear existing handlers
    if logger.hasHandlers():
        logger.handlers.clear()

    # Formatter
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')

    # File handler
    fh = logging.FileHandler(log_file, mode='w', encoding='utf-8')
    fh.setLevel(logging.INFO)
    fh.setFormatter(formatter)

    # Console handler
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(formatter)

    logger.addHandler(fh)
    logger.addHandler(ch)

    return logger

def print_separator(char: str = "=", length: int = 60):
    """Print a separator line"""
    print(char * length)

def count_trainable_parameters(model):
    """Count trainable parameters"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def format_time(seconds):
    """Convert seconds to human-readable format"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60
    if hours > 0:
        return f"{hours}h {minutes}m {secs:.1f}s"
    elif minutes > 0:
        return f"{minutes}m {secs:.1f}s"
    else:
        return f"{secs:.1f}s"

def log_metrics(metrics, epoch, stage="Train", logger=None):
    """Log metrics dictionary"""
    msg = f"{stage} | Epoch {epoch}: " + " | ".join(
        [f"{k}: {v:.4f}" for k, v in metrics.items() if isinstance(v, (int, float))]
    )
    if logger:
        logger.info(msg)
    else:
        print(msg)

def check_image_validity(image_path):
    """Verify image can be loaded and has correct dimensions"""
    try:
        import cv2
        img = cv2.imread(str(image_path))
        if img is None:
            return False, "Cannot read image"
        if img.shape[0] < 64 or img.shape[1] < 64:
            return False, "Image too small"
        return True, "OK"
    except Exception as e:
        return False, str(e)

def aggregate_patch_predictions(patch_probs, method='mean'):
    """
    Aggregate patch-level predictions to image-level

    Args:
        patch_probs: Array of probabilities for each patch (N,)
        method: 'mean', 'max', or 'vote'

    Returns:
        image_prob: Final image-level probability
    """
    if method == 'mean':
        return patch_probs.mean()
    elif method == 'max':
        return patch_probs.max()
    elif method == 'vote':
        votes = (patch_probs > 0.5).sum()
        return votes / len(patch_probs)
    else:
        raise ValueError(f"Unknown aggregation method: {method}")

if __name__ == "__main__":
    print("Utility functions loaded successfully")
