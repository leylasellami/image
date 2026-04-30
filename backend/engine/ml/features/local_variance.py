"""
Local variance/block-based features for detecting spliced regions.
"""
import numpy as np
import cv2


def extract_local_variance_features(image_array):
    """
    Extract local variance statistics from image blocks.
    
    Helps detect regions with different characteristics (splicing detection).
    
    Args:
        image_array: RGB numpy array (0-1 range).
    
    Returns:
        numpy.ndarray: 8 local variance features.
    """
    if len(image_array.shape) == 3:
        gray = cv2.cvtColor((image_array * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    else:
        gray = (image_array * 255).astype(np.uint8)
    
    features = []
    
    variance_stats = compute_block_variance(gray)
    features.extend(variance_stats)
    
    entropy_stats = compute_local_entropy(gray)
    features.extend(entropy_stats)
    
    return np.array(features, dtype=np.float32)


def compute_block_variance(gray, block_size=16):
    """
    Compute variance statistics over image blocks.
    """
    h, w = gray.shape
    
    variances = []
    
    for i in range(0, h - block_size, block_size):
        for j in range(0, w - block_size, block_size):
            block = gray[i:i+block_size, j:j+block_size]
            var = np.var(block.astype(np.float32))
            variances.append(var)
    
    if not variances:
        variances = [0.0]
    
    variances = np.array(variances)
    
    return [
        np.mean(variances),
        np.std(variances),
        np.min(variances),
        np.max(variances),
        np.percentile(variances, 25),
        np.percentile(variances, 75)
    ]


def compute_local_entropy(gray, block_size=16):
    """
    Compute local entropy statistics.
    """
    h, w = gray.shape
    
    entropies = []
    
    for i in range(0, h - block_size, block_size):
        for j in range(0, w - block_size, block_size):
            block = gray[i:i+block_size, j:j+block_size]
            
            hist, _ = np.histogram(block.ravel(), bins=32, range=(0, 256))
            hist = hist / (hist.sum() + 1e-10)
            
            entropy = -np.sum(hist * np.log2(hist + 1e-10))
            entropies.append(entropy)
    
    if not entropies:
        entropies = [0.0]
    
    entropies = np.array(entropies)
    
    return [
        np.mean(entropies),
        np.std(entropies)
    ]