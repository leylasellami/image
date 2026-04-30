"""
Forensic Feature Enhancement Module
Adds high-frequency channels to highlight tampering artifacts
"""

import cv2
import numpy as np

def add_laplacian_channel(image):
    """
    Add Laplacian (high-pass filter) as 4th channel
    Highlights edges, compression artifacts, blur

    Args:
        image: RGB numpy array (H, W, 3), uint8 [0-255]

    Returns:
        fused: 4-channel image (H, W, 4) with Laplacian as 4th channel
    """
    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    # Apply Laplacian (2nd derivative — edge detection)
    laplacian = cv2.Laplacian(gray, cv2.CV_64F, ksize=3)

    # Normalize to [0, 255]
    laplacian = cv2.normalize(laplacian, None, 0, 255, cv2.NORM_MINMAX)
    laplacian = laplacian.astype(np.uint8)

    # Concatenate as 4th channel
    fused = np.concatenate([image, laplacian[:, :, np.newaxis]], axis=2)
    return fused  # (H, W, 4)

def add_ela_channel(image, quality=90):
    """
    Error Level Analysis channel
    Save with high quality JPEG, subtract from original

    Args:
        image: RGB uint8
        quality: JPEG quality for reference (90-100)

    Returns:
        ela_channel: normalized error as single channel
    """
    # Encode with high quality
    _, encoded = cv2.imencode('.jpg', image, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    decoded = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)

    # Compute absolute difference
    ela = cv2.absdiff(image, decoded)
    ela_gray = cv2.cvtColor(ela, cv2.COLOR_RGB2GRAY)

    # Normalize
    ela_norm = cv2.normalize(ela_gray, None, 0, 255, cv2.NORM_MINMAX)
    return ela_norm.astype(np.uint8)

def extract_forensic_features(image):
    """
    Extract forensic feature vector (simple statistics from forensic channel)

    Returns:
        features: 5-dim vector
        [mean_laplacian, std_laplacian, max_laplacian,
         entropy_laplacian, high_freq_energy]
    """
    # Get Laplacian
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_64F, ksize=3)

    # Statistics
    mean = np.abs(lap).mean()
    std = np.abs(lap).std()
    max_val = np.abs(lap).max()

    # Entropy approximation
    hist, _ = np.histogram(np.abs(lap).flatten(), bins=50, density=True)
    entropy = -np.sum(hist * np.log(hist + 1e-10))

    # High-frequency energy
    energy = np.sum(lap**2)

    return np.array([mean, std, max_val, entropy, energy], dtype=np.float32)

if __name__ == "__main__":
    # Test
    import sys
    dummy = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
    fused = add_laplacian_channel(dummy)
    print(f"Input: {dummy.shape}, Output: {fused.shape}")
    feats = extract_forensic_features(dummy)
    print(f"Forensic features: {feats}")
