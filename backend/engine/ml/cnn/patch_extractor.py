"""
Patch Extractor Module
Extract and manage patches from images
"""

import cv2
import numpy as np
from typing import Tuple, List

from .config import IMAGE_SIZE, PATCH_SIZE

def extract_patches(image: np.ndarray) -> np.ndarray:
    """
    Extract non-overlapping patches from a single image

    Args:
        image: RGB image of shape (H, W, 3) - expects (256, 256, 3)

    Returns:
        patches: Array of shape (num_patches, patch_h, patch_w, 3)
                 where num_patches = 16 for 256x256 with 64x64 patches
    """
    if image.shape[0] != IMAGE_SIZE or image.shape[1] != IMAGE_SIZE:
        image = cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE))

    patches = []
    for y in range(0, IMAGE_SIZE, PATCH_SIZE):
        for x in range(0, IMAGE_SIZE, PATCH_SIZE):
            patch = image[y:y+PATCH_SIZE, x:x+PATCH_SIZE]
            patches.append(patch)

    return np.array(patches)  # (16, 64, 64, 3)

def reconstruct_from_patches(patches: np.ndarray) -> np.ndarray:
    """
    Reconstruct image from patches (for visualization/inference aggregation)

    Args:
        patches: Array of shape (num_patches, patch_h, patch_w, 3)

    Returns:
        image: Reconstructed image of shape (IMAGE_SIZE, IMAGE_SIZE, 3)
    """
    num_patches_side = IMAGE_SIZE // PATCH_SIZE
    rows = []

    for i in range(num_patches_side):
        row_patches = patches[i * num_patches_side : (i + 1) * num_patches_side]
        row = np.concatenate(row_patches, axis=1)
        rows.append(row)

    image = np.concatenate(rows, axis=0)
    return image

def extract_patches_batch(images: np.ndarray) -> np.ndarray:
    """
    Extract patches from a batch of images

    Args:
        images: Batch of images shape (B, H, W, 3)

    Returns:
        patches_batch: Array of shape (B, num_patches, patch_h, patch_w, 3)
    """
    batch_patches = []
    for img in images:
        patches = extract_patches(img)
        batch_patches.append(patches)

    return np.array(batch_patches)

def get_patch_coordinates(patch_idx: int) -> Tuple[int, int, int, int]:
    """
    Get (y, x, h, w) coordinates for a given patch index (0-15)

    Args:
        patch_idx: Index from 0 to 15 (for 4x4 grid)

    Returns:
        (y, x, height, width)
    """
    grid_size = IMAGE_SIZE // PATCH_SIZE  # 4
    row = patch_idx // grid_size
    col = patch_idx % grid_size
    y = row * PATCH_SIZE
    x = col * PATCH_SIZE
    return y, x, PATCH_SIZE, PATCH_SIZE

if __name__ == "__main__":
    # Test patch extraction
    import cv2
    from pathlib import Path

    # Load sample image
    test_img = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)

    patches = extract_patches(test_img)
    print(f"Extracted {len(patches)} patches of shape {patches[0].shape}")

    # Test reconstruction
    reconstructed = reconstruct_from_patches(patches)
    print(f"Reconstructed image shape: {reconstructed.shape}")

    # Verify reconstruction
    if np.allclose(test_img, reconstructed):
        print("[OK] Reconstruction perfect")
    else:
        print("[ERROR] Reconstruction has errors")
