"""
Complete feature extraction module for image forensics.
Enhanced version with forensic-specific features.
"""
import numpy as np
from .preprocess import load_and_preprocess
from .edge import extract_edge_features
from .texture import extract_texture_features
from .color import extract_color_features
from .jpeg_artifacts import extract_jpeg_features
from .ela_detector import extract_ela_features
from .local_variance import extract_local_variance_features


FEATURE_NAMES = [
    'edge_density', 'mean_edge_strength',
    'lbp_hist_0', 'lbp_hist_1', 'lbp_hist_2', 'lbp_hist_3', 'lbp_hist_4', 'lbp_hist_5',
    'lbp_hist_6', 'lbp_hist_7', 'lbp_hist_8', 'lbp_hist_9', 'lbp_hist_10', 'lbp_hist_11',
    'lbp_hist_12', 'lbp_hist_13', 'lbp_hist_14', 'lbp_hist_15', 'lbp_hist_16', 'lbp_hist_17',
    'lbp_hist_18', 'lbp_hist_19', 'lbp_hist_20', 'lbp_hist_21', 'lbp_hist_22', 'lbp_hist_23',
    'lbp_hist_24', 'lbp_hist_25',
    'r_mean', 'g_mean', 'b_mean', 'r_std', 'g_std', 'b_std',
    'jpeg_var', 'jpeg_mean_abs', 'jpeg_sobel_mean', 'jpeg_lap_std',
    'jpeg_block', 'jpeg_quant',
    'ela_mean', 'ela_std', 'ela_max', 'ela_median', 'ela_high_err', 'ela_p95',
    'var_mean', 'var_std', 'var_min', 'var_max', 'var_p25', 'var_p75',
    'entropy_mean', 'entropy_std'
]


def extract_features(image_path):
    """
    Extract complete feature vector from an image.
    
    Feature groups:
    - Edge features (2): Canny edge density, mean strength
    - Texture features (26): LBP histogram
    - Color features (6): RGB mean/std
    - JPEG features (6): Compression artifacts
    - ELA features (6): Error level analysis
    - Local variance (8): Block-based statistics
    
    Total: 54-dimensional feature vector.
    
    Args:
        image_path: Path to the image file.
    
    Returns:
        numpy.ndarray: 54-dimensional feature vector.
    """
    img_array = load_and_preprocess(image_path)
    
    edge_feats = extract_edge_features(img_array)
    texture_feats = extract_texture_features(img_array)
    color_feats = extract_color_features(img_array)
    jpeg_feats = extract_jpeg_features(img_array)
    ela_feats = extract_ela_features(img_array)
    local_var_feats = extract_local_variance_features(img_array)
    
    edge_vector = np.array([edge_feats['edge_density'], edge_feats['mean_edge_strength']], dtype=np.float32)
    
    feature_vector = np.concatenate([
        edge_vector,
        texture_feats,
        color_feats,
        jpeg_feats,
        ela_feats,
        local_var_feats
    ])
    
    return feature_vector


def get_feature_names():
    """
    Return list of feature names.
    """
    return FEATURE_NAMES[:len(extract_features.__code__.co_consts[0])] if FEATURE_NAMES else None