"""
Dataset loader for CASIA 2.0 dataset.
"""
import os
import logging


logger = logging.getLogger(__name__)


def load_dataset(dataset_base_path):
    """
    Load CASIA 2.0 dataset and build image list with labels.
    
    Folder structure:
        dataset_base_path/Au/ -> Authentic (label 0)
        dataset_base_path/Tp/ -> Tampered (label 1)
    
    Args:
        dataset_base_path: Path to CASIA2.0_revised folder.
    
    Returns:
        list: List of tuples (image_path, label).
    """
    au_path = os.path.join(dataset_base_path, 'Au')
    tp_path = os.path.join(dataset_base_path, 'Tp')
    
    dataset = []
    
    if os.path.exists(au_path):
        au_files = [f for f in os.listdir(au_path) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tiff'))]
        for filename in au_files:
            image_path = os.path.join(au_path, filename)
            dataset.append((image_path, 0))
        logger.info(f"Loaded {len(au_files)} authentic images from Au folder")
    else:
        logger.warning(f"Authentic images folder not found: {au_path}")
    
    if os.path.exists(tp_path):
        tp_files = [f for f in os.listdir(tp_path) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tiff'))]
        for filename in tp_files:
            image_path = os.path.join(tp_path, filename)
            dataset.append((image_path, 1))
        logger.info(f"Loaded {len(tp_files)} tampered images from Tp folder")
    else:
        logger.warning(f"Tampered images folder not found: {tp_path}")
    
    logger.info(f"Total dataset size: {len(dataset)} images")
    
    return dataset