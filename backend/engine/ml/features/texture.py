"""
Texture features using Local Binary Pattern (LBP).
"""
import numpy as np
import cv2
from skimage.feature import local_binary_pattern


def extract_texture_features(image_array, num_bins=26):
    """
    Extract texture features using Local Binary Pattern (LBP).
    
    Args:
        image_array: RGB numpy array (0-1 range) or grayscale array.
        num_bins: Number of bins for LBP histogram. Default 26 for uniform LBP.
    
    Returns:
        numpy.ndarray: Uniform LBP histogram vector.
    """
    if len(image_array.shape) == 3:
        gray = cv2.cvtColor((image_array * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    else:
        gray = (image_array * 255).astype(np.uint8)
    
    radius = 1
    n_points = 8 * radius
    
    lbp = local_binary_pattern(gray, n_points, radius, method='uniform')
    
    hist, _ = np.histogram(lbp.ravel(), bins=num_bins, range=(0, n_points + 2))
    hist = hist.astype(np.float32)
    hist /= (hist.sum() + 1e-7)
    
    return hist