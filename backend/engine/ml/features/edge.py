"""
Edge detection features using Canny Edge Detection.
"""
import numpy as np
import cv2


def extract_edge_features(image_array):
    """
    Extract edge features from an image using Canny edge detection.
    
    Args:
        image_array: RGB numpy array (0-1 range) or grayscale array.
    
    Returns:
        dict: Dictionary containing 'edge_density' and 'mean_edge_strength'.
    """
    if len(image_array.shape) == 3:
        gray = cv2.cvtColor((image_array * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    else:
        gray = (image_array * 255).astype(np.uint8)
    
    edges = cv2.Canny(gray, 50, 150)
    
    edge_pixels = np.sum(edges > 0)
    total_pixels = edges.shape[0] * edges.shape[1]
    edge_density = edge_pixels / total_pixels
    
    mean_edge_strength = np.mean(edges[edges > 0]) if edge_pixels > 0 else 0.0
    
    return {
        'edge_density': float(edge_density),
        'mean_edge_strength': float(mean_edge_strength)
    }