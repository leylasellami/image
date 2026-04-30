"""
ML Inference Module — Unified Interface
Combines Traditional ML + CNN for Hybrid Analysis
"""

import os
import joblib
import numpy as np
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

# Global model references
_ml_model = None
_ml_scaler = None
_cnn_predictor = None
_initialized = False

def init_model_loader(models_dir):
    """Initialize both ML and CNN models"""
    global _ml_model, _ml_scaler, _cnn_predictor, _initialized

    if _initialized:
        return

    models_path = Path(models_dir)

    # Load traditional ML model (RandomForest + scaler)
    ml_model_path = models_path / "model.pkl"
    scaler_path = models_path / "scaler.pkl"

    if ml_model_path.exists():
        _ml_model = joblib.load(ml_model_path)
        logger.info(f"Loaded ML model from {ml_model_path}")
    else:
        logger.warning(f"ML model not found at {ml_model_path}")

    if scaler_path.exists():
        _ml_scaler = joblib.load(scaler_path)
        logger.info(f"Loaded scaler from {scaler_path}")
    else:
        logger.warning(f"Scaler not found at {scaler_path}")

    # Load CNN model
    cnn_model_path = models_path / "cnn_model_best.pth"
    if cnn_model_path.exists():
        try:
            from backend.engine.ml.cnn.predict import CNNPredictor
            _cnn_predictor = CNNPredictor(str(cnn_model_path))
            logger.info(f"Loaded CNN model from {cnn_model_path}")
        except Exception as e:
            logger.error(f"Failed to load CNN model: {e}")
            _cnn_predictor = None
    else:
        logger.warning(f"CNN model not found at {cnn_model_path}")

    _initialized = True
    logger.info("Model initialization complete")

def predict_image(image_path, use_hybrid=True):
    """
    Predict if image is tampered using hybrid approach

    Args:
        image_path: Path to image file
        use_hybrid: If True, combines ML + CNN. If False, uses ML only.

    Returns:
        dict: {
            'prediction': 'Authentic' or 'Tampered',
            'confidence': float (0-1),
            'ml_score': float,
            'cnn_score': float,
            'hybrid_score': float,
            'method': 'hybrid' or 'ml_only'
        }
    """
    global _ml_model, _ml_scaler, _cnn_predictor

    if not _initialized:
        raise RuntimeError("Models not initialized. Call init_model_loader() first.")

    results = {
        'prediction': None,
        'confidence': 0.0,
        'ml_score': None,
        'cnn_score': None,
        'hybrid_score': None,
        'method': 'unknown'
    }

    # 1. Get ML prediction (existing system)
    ml_score = None
    if _ml_model is not None and _ml_scaler is not None:
        try:
            from backend.engine.ml.features.feature_extractor import extract_features
            features = extract_features(image_path)  # 54-dim vector
            features_scaled = _ml_scaler.transform([features])
            ml_prob = _ml_model.predict_proba(features_scaled)[0][1]  # P(tampered)
            ml_score = float(ml_prob)
            results['ml_score'] = ml_score
        except Exception as e:
            logger.error(f"ML prediction failed: {e}")

    # 2. Get CNN prediction (new system)
    cnn_score = None
    if _cnn_predictor is not None:
        try:
            cnn_prob, _ = _cnn_predictor.predict_image(image_path)
            cnn_score = float(cnn_prob)
            results['cnn_score'] = cnn_score
        except Exception as e:
            logger.error(f"CNN prediction failed: {e}")

    # 3. Combine scores
    if ml_score is not None and cnn_score is not None and use_hybrid:
        # Weighted average (tunable weights)
        ml_weight = 0.4  # Conservative weight for traditional ML
        cnn_weight = 0.6  # Higher weight for CNN (better on CASIA)
        hybrid_score = ml_weight * ml_score + cnn_weight * cnn_score
        results['hybrid_score'] = hybrid_score
        final_score = hybrid_score
        results['method'] = 'hybrid'
    elif cnn_score is not None:
        final_score = cnn_score
        results['method'] = 'cnn_only'
    elif ml_score is not None:
        final_score = ml_score
        results['method'] = 'ml_only'
    else:
        raise RuntimeError("No models available for prediction")

    # Threshold optimization (use optimal threshold if available)
    threshold = 0.5  # Default
    threshold_path = Path(models_dir) / "optimal_threshold.txt"
    if threshold_path.exists():
        try:
            with open(threshold_path, 'r') as f:
                threshold = float(f.read().strip())
        except:
            pass

    # Apply threshold
    prediction = "Tampered" if final_score >= threshold else "Authentic"
    confidence = final_score if prediction == "Tampered" else 1.0 - final_score

    results['prediction'] = prediction
    results['confidence'] = confidence
    results['threshold'] = threshold

    return results

def get_patch_heatmap(image_path):
    """
    Generate patch-level heatmap for visualization

    Returns:
        List of (patch_index, probability) tuples
    """
    global _cnn_predictor

    if _cnn_predictor is None:
        return None

    try:
        _, patch_probs, _ = _cnn_predictor.get_patch_predictions(image_path)
        heatmap = [(i, float(p)) for i, p in enumerate(patch_probs)]
        return heatmap
    except Exception as e:
        logger.error(f"Heatmap generation failed: {e}")
        return None

def predict_batch(image_paths):
    """Predict on multiple images"""
    results = []
    for path in image_paths:
        try:
            result = predict_image(path)
            result['image'] = str(Path(path).name)
            results.append(result)
        except Exception as e:
            logger.error(f"Failed to predict {path}: {e}")
            results.append({
                'image': str(Path(path).name),
                'error': str(e),
                'prediction': None
            })
    return results
