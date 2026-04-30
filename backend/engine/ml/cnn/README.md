# CNN Tampering Detection Module

Lightweight Convolutional Neural Network for Image Tampering Detection using CASIA 2.0 dataset.

## Architecture

```
Input: 256x256 RGB Image
        ↓
Extract 16 patches (64x64 each)
        ↓
CNN for each patch:
  [Conv(3→32, 3x3) + BN + ReLU + MaxPool]
  ↓
  [Conv(32→64, 3x3) + BN + ReLU + MaxPool]
  ↓
  [Conv(64→128, 3x3) + BN + ReLU + MaxPool]
  ↓
  Flatten (8192 features)
  ↓
  [FC(8192→128) + ReLU + Dropout(0.5)]
  ↓
  [FC(128→1) + Sigmoid]
        ↓
Patch probabilities (16)
        ↓
Mean aggregation
        ↓
Image-level probability [0,1]
```

**Total Parameters:** 1,142,529 (lightweight, fast inference)

## Directory Structure

```
backend/engine/ml/cnn/
├── __init__.py           # Module init
├── config.py             # Configuration (paths, hyperparams)
├── dataset_loader.py     # CASIA 2.0 dataset + patch extraction
├── patch_extractor.py    # Patch utilities
├── preprocessing.py      # Image loading & normalization
├── model.py              # CNN architecture (TamperingCNN)
├── train.py              # Main training script
├── evaluate.py           # Metrics (accuracy, precision, recall, F1)
├── predict.py            # Inference on single images
├── utils.py              # Helpers (seeding, logging, checkpoint)
├── test.py               # Component tests (no dataset required)
├── README.md             # This file
└── DATASET_README.md     # Dataset download instructions

models/
└── cnn_model_best.pth    # Trained model (output)

logs/
├── cnn_training.log      # Training log (output)
├── classification_report.txt  # Metrics (output)
└── training_curves.png   # Plots (output)
```

## Requirements

- Python 3.8+
- PyTorch 2.0+ (CPU or CUDA)
- torchvision
- opencv-python
- numpy
- scikit-learn
- tqdm
- matplotlib

Install all dependencies:
```bash
pip install torch torchvision opencv-python numpy scikit-learn tqdm matplotlib
```

## Dataset Setup

**CASIA 2.0 Revised** dataset (~7 GB) must be downloaded separately.

1. Register at http://www.forensics.idm.pi.tum.de/casia2
2. Download the "CASIA 2.0 Revised" dataset
3. Extract to:

```
backend/dataset/CASIA2.0_revised/
    ├── Au/    (authentic images, e.g., Au_ani_00001.jpg)
    └── Tp/    (tampered images, e.g., Tp_D_CNN_00001.jpg)
```

### Directory Structure Expected

```
image-forensics-ai/
├── backend/
│   ├── dataset/
│   │   └── CASIA2.0_revised/
│   │       ├── Au/
│   │       │   ├── Au_ani_00001.jpg
│   │       │   └── ...
│   │       └── Tp/
│   │           ├── Tp_D_CNN_00001.jpg
│   │           └── ...
│   └── engine/
│       └── ml/
│           └── cnn/
│               ├── train.py
│               └── ...
├── models/          ← trained models saved here
└── logs/            ← training logs saved here
```

## Quick Start

### 1. Test the module (no dataset needed)

Verify the architecture and pipeline work:

```bash
python -m backend.engine.ml.cnn.test
```

Expected output:
```
[TEST 1] Model Architecture
Total Trainable Parameters: 1,142,529
[OK] Forward pass successful

[TEST 2] Patch Extraction
[OK] Extracted 16 patches

[TEST 3] Preprocessing
[OK] Preprocessing works correctly

[TEST 4] Full Pipeline
[OK] Full pipeline test complete

[PASS] | All tests
ALL TESTS PASSED
```

### 2. Train the model

Ensure dataset is in `backend/dataset/CASIA2.0_revised/` then run:

```bash
python -m backend.engine.ml.cnn.train
```

**Training process:**
- Loads CASIA 2.0 dataset
- Splits into Train (70%), Val (15%), Test (15%)
- Extracts 64x64 patches from each 256x256 image (16 patches/image)
- Applies data augmentation (flips, rotation, brightness/contrast)
- Trains CNN with Adam optimizer (lr=0.001)
- Uses early stopping (patience=5)
- Saves best model to `models/cnn_model_best.pth`

**Expected output:**
```
============================================================
CNN TAMPERING DETECTION - TRAINING PIPELINE
============================================================

[1/4] Loading dataset and creating dataloaders...
[OK] Dataset loaded successfully
Train images:  X
Val images:   Y
Test images:  Z
Total patches (approx): N

[2/4] Creating CNN model...
Total Trainable Parameters: 1,142,529

[3/4] Training model...
Epoch 1/25
Train Loss: 0.6523 | Train Acc: 0.612
Val   Loss: 0.5981 | Val   Acc: 0.689
...

[4/4] Evaluating model on test set...
[OK] Best model loaded from checkpoint

============================================================
EVALUATION REPORT - TEST SET
============================================================
Accuracy:          0.82XX
Precision:         0.81XX
Recall (Overall):  0.83XX
F1-Score:          0.82XX
Tampered Recall:   0.XX  [IMPORTANT]
ROC AUC:           0.90XX
Confusion Matrix:
  TN:   XXX  FP:   XXX
  FN:   XXX  TP:   XXX
============================================================

[OK] Model saved to: models/cnn_model_best.pth
[OK] Logs saved to:  logs/cnn_training.log
[OK] Report saved to: logs/classification_report.txt
```

### 3. Inference on single image

```python
from backend.engine.ml.cnn.predict import CNNPredictor

# Load predictor (uses best model)
predictor = CNNPredictor()

# Predict
image_path = "path/to/image.jpg"
probability, label = predictor.predict_image(image_path)

print(f"Tampered probability: {probability:.4f}")
print(f"Decision: {label}")
# Output: "Tampered" or "Authentic"
```

For detailed patch-level predictions:
```python
prob, patch_probs, label = predictor.get_patch_predictions(image_path)
print(f"Patch probabilities: {patch_probs}")
```

## Performance Targets

| Metric | Target Range | Expected |
|--------|-------------|----------|
| Accuracy | 0.80 - 0.88 | ~0.83 |
| Precision | 0.78 - 0.88 | ~0.82 |
| Recall | 0.78 - 0.88 | ~0.83 |
| **Tampered Recall** | **0.55 - 0.75** | **~0.65** |
| F1-Score | 0.80 - 0.85 | ~0.82 |
| ROC AUC | 0.90 - 0.94 | ~0.92 |

**Note:** Accuracy = 1.00 indicates overfitting. Aim for realistic values.

## Model Details

### Patch-Based Training

Why patches?
- **Increased dataset size**: 1 image → 16 training samples
- **Local tampering detection**: CNN learns local forensic traces
- **Better generalization**: Model focuses on patches, not image content

### Data Augmentation

Safe augmentations (preserve forensic traces):
- Horizontal flip (p=0.5)
- Vertical flip (p=0.5)
- Rotation (±15°)
- Brightness adjustment (factor=0.2)
- Contrast adjustment (factor=0.2)

⚠️ Avoid: crops, cuts, blur, noise (may destroy tampering artifacts)

### Overfitting Prevention

- **Batch Normalization**: After each conv layer (stabilizes training)
- **Dropout**: 50% dropout before final FC layer
- **Data Augmentation**: Increases effective dataset size
- **Early Stopping**: Monitors validation loss, patience=5 epochs

## Configuration

Edit `config.py` to adjust:

```python
IMAGE_SIZE = 256        # Input image size
PATCH_SIZE = 64         # Patch size (non-overlapping grid)
BATCH_SIZE = 32         # Training batch size
LEARNING_RATE = 0.001   # Adam optimizer learning rate
NUM_EPOCHS = 25         # Max training epochs
EARLY_STOPPING_PATIENCE = 5  # Stop if val loss doesn't improve
TRAIN_RATIO = 0.70      # 70% training
VAL_RATIO = 0.15        # 15% validation
TEST_RATIO = 0.15       # 15% test
```

## Evaluation Metrics

After training, the following metrics are computed:

- **Accuracy**: (TP+TN) / Total
- **Precision**: TP / (TP+FP)  — How many predicted tampered are actually tampered
- **Recall**: TP / (TP+FN)  — How many actual tampered images were detected
- **F1-Score**: Harmonic mean of precision and recall
- **Tampered Recall**: Recall for class 1 (tampered) — **MOST IMPORTANT**
- **ROC AUC**: Area under ROC curve

### Confusion Matrix

```
            Predicted
            Authentic  Tampered
Actual
Authentic    TN        FP
Tampered     FN        TP
```

Focus on:
- **FN (False Negatives)**: Tampered images classified as authentic → **WORST ERROR**
- **TP (True Positives)**: Correctly detected tampered → **Goal is to maximize**
- **Tampered Recall** = TP / (TP + FN)

## Outputs

After training completes:

```
models/
  └── cnn_model_best.pth     # Best model checkpoint

logs/
  ├── cnn_training.log       # Full training log (timestamps, metrics per epoch)
  ├── classification_report.txt    # Detailed metrics
  └── training_curves.png    # Loss & accuracy plots
```

### Checkpoint Format

```python
checkpoint = {
    'epoch': 23,
    'model_state_dict': { ... },  # CNN weights
    'val_loss': 0.5234,          # Best validation loss
    'history': {                 # Full history
        'train_loss': [...],
        'train_acc': [...],
        'val_loss': [...],
        'val_acc': [...]
    },
    'training_time': 1234.56
}
```

## Future Integration

The CNN module is designed to complement the existing ML system.

### Hybrid System (Future)

```
Image → CNN (patch-level) + ML (image-level features)
         ↓
Feature Concatenation → Meta-Classifier → Final Decision
```

**CNN output compatibility:**
```python
# Image-level probability
cnn_prob = predictor.predict_image(image)[0]

# Patch-level analysis
prob, patch_probs, label = predictor.get_patch_predictions(image)

# Patch_probs shape: (16,) - one per patch
# Can aggregate with other methods:
from .utils import aggregate_patch_predictions
image_prob = aggregate_patch_predictions(patch_probs, method='mean')
```

To integrate with existing ML system:
1. Extract `cnn_prob` for each image
2. Extract ML features (from `features/` module)
3. Concatenate: `[ml_features..., cnn_prob]` → new feature vector
4. Train hybrid classifier (RandomForest, XGBoost, etc.)

## Troubleshooting

### "No module named 'backend'"

Fix: Run from project root:
```bash
cd D:\imaga-model\image-forensics-ai
python -m backend.engine.ml.cnn.train
```

### "CUDA out of memory"

Reduce batch size in `config.py`:
```python
BATCH_SIZE = 16  # or 8
```

### "Dataset directory not found"

Ensure directory exists:
```bash
ls backend/dataset/CASIA2.0_revised/Au   # Should list files
ls backend/dataset/CASIA2.0_revised/Tp   # Should list files
```

If empty → Download CASIA 2.0 dataset (see DATASET_README.md)

### "All tests passed but training crashes with empty dataset"

Issue: Dataset path incorrect.
Fix: Edit `config.py` line 20-22 to point to correct dataset path.

### "Training very slow"

Normal for CPU: 25 epochs might take 2-4 hours on CPU.
- Enable GPU if available: `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118`
- Reduce `NUM_EPOCHS` to 15 for quick test
- Reduce dataset size for prototyping (edit `dataset_loader.py` temporarily)

### "Low Tampered Recall (< 0.5)"

Causes:
- Dataset imbalanced? Check Au/Tp counts (should be roughly equal)
- Model overfitting? Increase dropout to 0.6, or add more augmentation
- Too few epochs? Increase to 30-40

### "High training accuracy but low validation (overfitting)"

Solutions:
- Increase dropout rate: `model = TamperingCNN(dropout_rate=0.6)`
- Add L2 regularization: in `train.py`, change optimizer:
  ```python
  optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
  ```
- Reduce model capacity: fewer filters (16, 32, 64 instead of 32, 64, 128)
- More augmentation: add ColorJitter (±0.3), RandomRotation(30)

## File Sizes

| File | Description | Size |
|------|-------------|------|
| `cnn_model_best.pth` | Trained weights (best) | ~5 MB |
| `cnn_training.log` | Training log (text) | ~10 KB |
| `classification_report.txt` | Metrics report | ~2 KB |
| `training_curves.png` | Plots (PNG) | ~100 KB |

## Contributing

- Add new architectures (ResNet18, EfficientNet) in `model.py`
- Experiment with patch sizes (32x32, 128x128)
- Try different aggregation methods (max pooling, weighted)
- Implement test-time augmentation (TTA)

## License

Academic use only. CASIA 2.0 dataset is copyrighted.

## Citations

If you use this code, please cite:

```
@inproceedings{dong2013casia,
  title={CASIA image tampering detection evaluation database},
  author={Dong, Jing and Wang, Wei and Tan, Tieniu},
  booktitle={IEEE China Summit & International Conference on Signal and Information Processing},
  year={2013}
}
```

---

**Last Updated:** 2026-04-19
**Version:** 1.0.0
**Status:** Production-ready for CASIA 2.0
