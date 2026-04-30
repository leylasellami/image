"""
Error Level Analysis (ELA) features for manipulation detection.
"""
import numpy as np
import cv2
from PIL import Image
import io


def extract_ela_features(image_array):
    """
    Extract ELA (Error Level Analysis) features.
    
    Re-saves and re-compresses to detect manipulation traces.
    
    Args:
        image_array: RGB numpy array (0-1 range).
    
    Returns:
        numpy.ndarray: 6 ELA-related features.
    """
    if len(image_array.shape) == 3:
        gray = cv2.cvtColor((image_array * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    else:
        gray = (image_array * 255).astype(np.uint8)
    
    features = []
    
    ela_stats = compute_ela_analysis(gray)
    features.extend(ela_stats)
    
    return np.array(features, dtype=np.float32)


def compute_ela_analysis(gray):
    """
    Perform simple ELA analysis by re-compressing.
    """
    pil_image = Image.fromarray(gray)
    
    buffer1 = io.BytesIO()
    pil_image.save(buffer1, format='JPEG', quality=95)
    buffer1.seek(0)
    img1 = Image.open(buffer1).convert('L')
    
    buffer2 = io.BytesIO()
    img1.save(buffer2, format='JPEG', quality=85)
    buffer2.seek(0)
    img2 = Image.open(buffer2).convert('L')
    
    arr1 = np.array(img1, dtype=np.float32)
    arr2 = np.array(img2, dtype=np.float32)
    
    if arr1.shape != arr2.shape:
        arr2 = cv2.resize(arr2, (arr1.shape[1], arr1.shape[0]))
    
    diff = np.abs(arr1 - arr2)
    
    ela_mean = np.mean(diff)
    ela_std = np.std(diff)
    ela_max = np.max(diff)
    ela_median = np.median(diff)
    
    high_error_pixels = np.sum(diff > 20) / diff.size
    
    return [ela_mean, ela_std, ela_max, ela_median, high_error_pixels, np.percentile(diff, 95)]