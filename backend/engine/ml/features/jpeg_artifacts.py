"""
JPEG compression artifact detection.
"""
import numpy as np
import cv2


def extract_jpeg_features(image_array):
    """
    Extract JPEG compression artifact features.
    
    Detects quantization artifacts by analyzing DCT-like patterns.
    
    Args:
        image_array: RGB numpy array (0-1 range).
    
    Returns:
        numpy.ndarray: 8 JPEG-related features.
    """
    if len(image_array.shape) == 3:
        gray = cv2.cvtColor((image_array * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    else:
        gray = (image_array * 255).astype(np.uint8)
    
    features = []
    
    high_freq_energy = compute_high_freq_energy(gray)
    features.extend(high_freq_energy)
    
    block_artifacts = compute_block_artifacts(gray)
    features.append(block_artifacts)
    
    quantization_pattern = compute_quantization_pattern(gray)
    features.append(quantization_pattern)
    
    return np.array(features, dtype=np.float32)


def compute_high_freq_energy(gray):
    """
    Compute high frequency energy using Laplacian.
    """
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    variance = np.var(laplacian)
    mean_abs = np.mean(np.abs(laplacian))
    
    sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    sobel_mag = np.sqrt(sobelx**2 + sobely**2)
    sobel_mean = np.mean(sobel_mag)
    
    return [variance, mean_abs, sobel_mean, np.std(laplacian)]


def compute_block_artifacts(gray):
    """
    Detect JPEG blocking artifacts (8x8 block structure).
    """
    h, w = gray.shape
    
    block_diffs = []
    
    for i in range(0, h - 8, 8):
        for j in range(0, w - 8, 8):
            block = gray[i:i+8, j:j+8]
            
            if j + 8 < w:
                right_col = block[:, -1]
                next_col = gray[i:i+8, j+8]
                diff = np.mean(np.abs(right_col.astype(float) - next_col.astype(float)))
                block_diffs.append(diff)
            
            if i + 8 < h:
                bottom_row = block[-1, :]
                next_row = gray[i+8, j:j+8]
                diff = np.mean(np.abs(bottom_row.astype(float) - next_row.astype(float)))
                block_diffs.append(diff)
    
    return np.mean(block_diffs) if block_diffs else 0.0


def compute_quantization_pattern(gray):
    """
    Check for DCT quantization pattern regularity.
    """
    from scipy.fftpack import fft2, fftshift
    
    h, w = gray.shape
    crop_size = min(h, w, 256)
    gray_crop = gray[:crop_size, :crop_size]
    
    f = fft2(gray_crop)
    f_shift = fftshift(f)
    
    magnitude = np.abs(f_shift)
    
    center_y, center_x = crop_size // 2, crop_size // 2
    
    energy_low = np.sum(magnitude[center_y-4:center_y+4, center_x-4:center_x+4])
    energy_high = np.sum(magnitude)
    
    ratio = energy_low / (energy_high + 1e-10)
    
    return float(ratio)