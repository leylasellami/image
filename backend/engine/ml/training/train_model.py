"""
Model training module.
"""
import os
import logging
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
import numpy as np

from ..features.feature_extractor import extract_features


logger = logging.getLogger(__name__)


def train_random_forest(X_train, y_train, X_val=None, y_val=None, models_dir=None):
    """
    Train Random Forest classifier on extracted features.
    
    Model Parameters:
        n_estimators = 150
        max_depth = 20
        random_state = 42
        class_weight = "balanced"
    
    Args:
        X_train: List of training image paths.
        y_train: List of training labels.
        X_val: List of validation image paths (optional).
        y_val: List of validation labels (optional).
        models_dir: Directory to save model and scaler.
    
    Returns:
        tuple: (model, scaler, training_accuracy, validation_accuracy)
    """
    logger.info("Starting feature extraction for training data...")
    
    X_train_features = []
    for i, image_path in enumerate(X_train):
        if i % 100 == 0:
            logger.info(f"Processing training image {i}/{len(X_train)}")
        try:
            features = extract_features(image_path)
            X_train_features.append(features)
        except Exception as e:
            logger.warning(f"Failed to extract features from {image_path}: {e}")
    
    X_train_features = np.array(X_train_features)
    y_train_array = np.array(y_train)
    
    logger.info(f"Training features shape: {X_train_features.shape}")
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_features)
    
    logger.info("Training Random Forest classifier...")
    
    model = RandomForestClassifier(
        n_estimators=150,
        max_depth=20,
        random_state=42,
        class_weight='balanced',
        n_jobs=-1
    )
    
    model.fit(X_train_scaled, y_train_array)
    
    train_accuracy = model.score(X_train_scaled, y_train_array)
    logger.info(f"Training accuracy: {train_accuracy:.4f}")
    
    val_accuracy = None
    if X_val is not None and y_val is not None:
        logger.info("Extracting validation features...")
        X_val_features = []
        for image_path in X_val:
            try:
                features = extract_features(image_path)
                X_val_features.append(features)
            except Exception as e:
                logger.warning(f"Failed to extract features from {image_path}: {e}")
        
        X_val_features = np.array(X_val_features)
        X_val_scaled = scaler.transform(X_val_features)
        y_val_array = np.array(y_val)
        
        val_accuracy = model.score(X_val_scaled, y_val_array)
        logger.info(f"Validation accuracy: {val_accuracy:.4f}")
    
    if models_dir is not None:
        os.makedirs(models_dir, exist_ok=True)
        model_path = os.path.join(models_dir, 'model.pkl')
        scaler_path = os.path.join(models_dir, 'scaler.pkl')
        
        joblib.dump(model, model_path)
        logger.info(f"Model saved to {model_path}")
        
        joblib.dump(scaler, scaler_path)
        logger.info(f"Scaler saved to {scaler_path}")
    
    return model, scaler, train_accuracy, val_accuracy