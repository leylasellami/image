"""
Color features extraction module.
"""
import numpy as np


def extract_color_features(image_array):
    """
    Extract color features from RGB image.
    
    Args:
        image_array: RGB numpy array (0-1 range).
    
    Returns:
        numpy.ndarray: 6-dimensional vector [R_mean, G_mean, B_mean, R_std, G_std, B_std].
    """
    r_channel = image_array[:, :, 0]
    g_channel = image_array[:, :, 1]
    b_channel = image_array[:, :, 2]
    
    r_mean = np.mean(r_channel)
    g_mean = np.mean(g_channel)
    b_mean = np.mean(b_channel)
    
    r_std = np.std(r_channel)
    g_std = np.std(g_channel)
    b_std = np.std(b_channel)
    
    features = np.array([r_mean, g_mean, b_mean, r_std, g_std, b_std], dtype=np.float32)
    
    return features