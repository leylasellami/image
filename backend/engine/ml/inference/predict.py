"""
Prediction module for image forgery detection.
"""
import os
import logging
import numpy as np
from ..features.feature_extractor import extract_features
from ..models.model_loader import ModelLoader


logger = logging.getLogger(__name__)


MODEL_LOADER = None


def init_model_loader(models_dir):
    """
    Initialize the model loader with the models directory.
    
    Args:
        models_dir: Path to the models directory.
    """
    global MODEL_LOADER
    MODEL_LOADER = ModelLoader(models_dir)


def predict_image(image_path):
    """
    Predict whether an image is authentic or tampered.
    
    Args:
        image_path: Path to the image file.
    
    Returns:
        dict: Dictionary containing 'prediction' and 'confidence'.
            prediction: 'Authentic' or 'Tampered'
            confidence: float between 0 and 1
    
    Raises:
        ValueError: If model loader is not initialized.
        FileNotFoundError: If image file does not exist.
    """
    if MODEL_LOADER is None:
        raise ValueError("Model loader not initialized. Call init_model_loader() first.")
    
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image file not found: {image_path}")
    
    logger.info(f"Processing image: {image_path}")
    
    features = extract_features(image_path)
    features_scaled = MODEL_LOADER.get_scaler().transform(features.reshape(1, -1))
    
    prediction_proba = MODEL_LOADER.get_model().predict_proba(features_scaled)[0]
    
    predicted_class = np.argmax(prediction_proba)
    confidence = float(prediction_proba[predicted_class])
    
    label_map = {0: 'Authentic', 1: 'Tampered'}
    prediction = label_map[predicted_class]
    
    logger.info(f"Prediction: {prediction}, Confidence: {confidence:.4f}")
    
    return {
        'prediction': prediction,
        'confidence': confidence
    }