"""
Image preprocessing module for ML feature extraction.
"""
import numpy as np
from PIL import Image


def load_and_preprocess(image_path, target_size=(256, 256)):
    """
    Load an image, resize to target size, convert to RGB, and normalize.
    
    Args:
        image_path: Path to the image file.
        target_size: Tuple (width, height) for resizing. Default (256, 256).
    
    Returns:
        numpy.ndarray: Normalized RGB image array with values 0-1.
    """
    img = Image.open(image_path)
    
    if img.mode != 'RGB':
        img = img.convert('RGB')
    
    img = img.resize(target_size, Image.Resampling.LANCZOS)
    
    img_array = np.array(img, dtype=np.float32) / 255.0
    
    return img_array