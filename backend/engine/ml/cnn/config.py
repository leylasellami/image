"""
CNN Configuration for Image Tampering Detection — IMPROVED VERSION
CASIA 2.0 Dataset
"""

import os
from pathlib import Path
import torch

# ============================================================
# PATHS
# ============================================================
PROJECT_ROOT = Path(__file__).parent.parent.parent.parent.parent
BACKEND_DIR = PROJECT_ROOT / "backend"
DATASET_DIR = BACKEND_DIR / "dataset" / "CASIA2.0_revised"
AUTHENTIC_DIR = DATASET_DIR / "Au"
TAMPERED_DIR = DATASET_DIR / "Tp"

MODEL_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODEL_DIR / "cnn_model.pth"
BEST_MODEL_PATH = MODEL_DIR / "cnn_model_best.pth"
OPTIMAL_THRESHOLD_PATH = MODEL_DIR / "optimal_threshold.txt"

LOG_DIR = PROJECT_ROOT / "logs"
LOG_FILE = LOG_DIR / "cnn_training_improved.log"

# Ensure directories exist
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

# ============================================================
# TRAINING HYPERPARAMETERS
# ============================================================
IMAGE_SIZE = 256
PATCH_SIZE = 64
PATCHES_PER_IMAGE = (IMAGE_SIZE // PATCH_SIZE) ** 2  # 16

BATCH_SIZE = 32
LEARNING_RATE = 0.001
NUM_EPOCHS = 25
EARLY_STOPPING_PATIENCE = 7

# Train/Val/Test split
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Random seed
RANDOM_SEED = 42

# Device
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============================================================
# IMPROVEMENTS CONFIGURATION
# ============================================================

# 1. Class Imbalance Handling
USE_WEIGHTED_LOSS = True          # Apply class weights to loss
POS_WEIGHT = None                 # If None, auto-computed as n_neg / n_pos
USE_FOCAL_LOSS = False            # Alternative: focal loss
FOCAL_ALPHA = 0.8
FOCAL_GAMMA = 2.0

# 2. Data Balancing
USE_BALANCED_SAMPLER = True       # Balanced batch sampler (50/50 per batch)
OVERSAMPLE_TAMPERED = False       # Alternative: oversample minority class

# 3. Patch Aggregation (improved over simple mean)
PATCH_AGGREGATION = 'max_mean'    # Options: 'mean', 'max_mean', 'topk'
TOP_K_PATCHES = 4                 # Used when PATCH_AGGREGATION='topk'

# 4. Threshold Optimization
OPTIMIZE_THRESHOLD = True         # Find optimal threshold on validation
THRESHOLD_METRIC = 'f1'           # 'f1', 'recall', or 'precision'

# 5. Feature Enhancement — Forensic High-Frequency Features
USE_FORENSIC_FEATURES = True      # Enable Sobel gradient statistics in CNN
FORENSIC_DIM = 4                  # [mean_grad, std_grad, max_grad, energy]

# Normalization (ImageNet stats for RGB)
NORMALIZE_MEAN = [0.485, 0.456, 0.406]
NORMALIZE_STD  = [0.229, 0.224, 0.225]

