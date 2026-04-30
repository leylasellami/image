"""
CNN Module for Image Tampering Detection
Lightweight CNN using PyTorch

Components:
- dataset_loader: CASIA 2.0 dataset loading and patch extraction
- patch_extractor: Patch extraction utilities
- preprocessing: Image loading and normalization
- model: TamperingCNN architecture
- train: Training pipeline with early stopping
- evaluate: Evaluation metrics (accuracy, precision, recall, F1, confusion matrix)
- predict: Inference on single images
- utils: Helper functions (seeding, logging, checkpointing)

Quick Usage:
    # Train
    python -m backend.engine.ml.cnn.train

    # Test architecture
    python -m backend.engine.ml.cnn.test

    # Inference
    from backend.engine.ml.cnn.predict import CNNPredictor
    predictor = CNNPredictor()
    prob, label = predictor.predict_image("path/to/image.jpg")
"""

__version__ = "1.0.0"
__author__ = "Image Forensics AI"
