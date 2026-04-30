"""
Model evaluation module.
"""
import logging
import numpy as np
from sklearn.metrics import (
    accuracy_score, 
    precision_score, 
    recall_score, 
    f1_score, 
    confusion_matrix,
    classification_report
)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from ..features.feature_extractor import extract_features


logger = logging.getLogger(__name__)


def evaluate_model(model, scaler, X_test, y_test):
    """
    Evaluate the trained model on test data.
    
    Args:
        model: Trained RandomForestClassifier.
        scaler: Fitted StandardScaler.
        X_test: List of test image paths.
        y_test: List of test labels.
    
    Returns:
        dict: Dictionary containing evaluation metrics.
    """
    logger.info("Extracting features from test data...")
    
    X_test_features = []
    for i, image_path in enumerate(X_test):
        if i % 100 == 0:
            logger.info(f"Processing test image {i}/{len(X_test)}")
        try:
            features = extract_features(image_path)
            X_test_features.append(features)
        except Exception as e:
            logger.warning(f"Failed to extract features from {image_path}: {e}")
    
    X_test_features = np.array(X_test_features)
    y_test_array = np.array(y_test)
    
    X_test_scaled = scaler.transform(X_test_features)
    
    y_pred = model.predict(X_test_scaled)
    
    accuracy = accuracy_score(y_test_array, y_pred)
    precision = precision_score(y_test_array, y_pred, average='weighted')
    recall = recall_score(y_test_array, y_pred, average='weighted')
    f1 = f1_score(y_test_array, y_pred, average='weighted')
    
    conf_matrix = confusion_matrix(y_test_array, y_pred)
    
    report = classification_report(y_test_array, y_pred, target_names=['Authentic', 'Tampered'])
    
    logger.info(f"Test Accuracy: {accuracy:.4f}")
    logger.info(f"Test Precision: {precision:.4f}")
    logger.info(f"Test Recall: {recall:.4f}")
    logger.info(f"Test F1-Score: {f1:.4f}")
    logger.info(f"\nConfusion Matrix:\n{conf_matrix}")
    logger.info(f"\nClassification Report:\n{report}")
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'confusion_matrix': conf_matrix.tolist(),
        'classification_report': report
    }


def plot_confusion_matrix(conf_matrix, save_path=None):
    """
    Plot and optionally save confusion matrix.
    
    Args:
        conf_matrix: 2x2 confusion matrix array.
        save_path: Path to save the plot (optional).
    """
    plt.figure(figsize=(8, 6))
    plt.imshow(conf_matrix, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion Matrix')
    plt.colorbar()
    
    classes = ['Authentic', 'Tampered']
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=45)
    plt.yticks(tick_marks, classes)
    
    thresh = conf_matrix.max() / 2.
    for i in range(conf_matrix.shape[0]):
        for j in range(conf_matrix.shape[1]):
            plt.text(j, i, format(conf_matrix[i, j], 'd'),
                    horizontalalignment="center",
                    color="white" if conf_matrix[i, j] > thresh else "black")
    
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path)
        logger.info(f"Confusion matrix saved to {save_path}")
    
    plt.close()