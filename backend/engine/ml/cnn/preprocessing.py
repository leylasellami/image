"""
Preprocessing utilities
Image loading, normalization, conversion
"""

import cv2
import numpy as np
from pathlib import Path

from .config import IMAGE_SIZE

def load_and_preprocess_image(image_path: str | Path) -> np.ndarray:
    """
    Load a single image and preprocess it

    Args:
        image_path: Path to image file

    Returns:
        image: RGB numpy array of shape (IMAGE_SIZE, IMAGE_SIZE, 3)
    """
    # Read image
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Failed to load image: {image_path}")

    # Convert BGR to RGB
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Resize to target size
    image = cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE))

    return image

def load_and_preprocess_batch(image_paths: list) -> np.ndarray:
    """
    Load and preprocess a batch of images

    Args:
        image_paths: List of image file paths

    Returns:
        images: Array of shape (N, IMAGE_SIZE, IMAGE_SIZE, 3)
    """
    images = []
    for path in image_paths:
        img = load_and_preprocess_image(path)
        images.append(img)

    return np.array(images, dtype=np.uint8)

def normalize_image(image: np.ndarray) -> np.ndarray:
    """
    Normalize image to ImageNet stats (for pretrained compatibility)
    Mean: [0.485, 0.456, 0.406]
    Std:  [0.229, 0.224, 0.225]

    Args:
        image: RGB image (H, W, 3) in range [0, 255]

    Returns:
        normalized: Float32 tensor in range [0, 1] with ImageNet normalization
    """
    image = image.astype(np.float32) / 255.0

    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])

    normalized = (image - mean) / std
    return normalized

def denormalize_image(image: np.ndarray) -> np.ndarray:
    """
    Reverse ImageNet normalization (for visualization)

    Args:
        image: Normalized image

    Returns:
        denormalized: Image in [0, 255] range
    """
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])

    denormalized = image * std + mean
    denormalized = np.clip(denormalized * 255, 0, 255).astype(np.uint8)
    return denormalized

def is_valid_image(image_path: str | Path) -> bool:
    """
    Check if image file is valid and can be loaded

    Args:
        image_path: Path to image

    Returns:
        bool: True if valid
    """
    try:
        img = cv2.imread(str(image_path))
        if img is None:
            return False
        if img.shape[0] < 64 or img.shape[1] < 64:
            return False
        return True
    except:
        return False

if __name__ == "__main__":
    # Test preprocessing
    from pathlib import Path
    import os

    # Find a test image
    test_dir = Path(__file__).parent.parent.parent / "dataset" / "CASIA2.0_revised" / "Au"
    if test_dir.exists():
        test_files = list(test_dir.glob("*.jpg"))[:1]
        if test_files:
            img = load_and_preprocess_image(test_files[0])
            print(f"Loaded image shape: {img.shape}")
            print(f"Image dtype: {img.dtype}")
            print(f"Value range: [{img.min()}, {img.max()}]")

            norm = normalize_image(img)
            print("Normalized shape: {norm.shape}")
            print(f"Normalized mean: {norm.mean(axis=(0,1))}")

            print("[OK] Preprocessing test passed")
