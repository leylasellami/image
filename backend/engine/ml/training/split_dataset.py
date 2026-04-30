"""
Dataset splitting module.
"""
import logging
from sklearn.model_selection import train_test_split


logger = logging.getLogger(__name__)


def split_dataset(dataset, test_size=0.2, val_size=0.1, random_state=42):
    """
    Split dataset into training, validation, and testing sets.
    
    Split ratios:
        Training: 70%
        Validation: 10%
        Testing: 20%
    
    Args:
        dataset: List of tuples (image_path, label).
        test_size: Fraction for test set (0.2 = 20%).
        val_size: Fraction for validation from train (0.125 of 80% ≈ 10% of total).
        random_state: Random seed for reproducibility.
    
    Returns:
        tuple: (X_train, X_val, X_test, y_train, y_val, y_test)
    """
    X = [item[0] for item in dataset]
    y = [item[1] for item in dataset]
    
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, 
        test_size=test_size, 
        random_state=random_state, 
        stratify=y
    )
    
    val_proportion = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val,
        test_size=val_proportion,
        random_state=random_state,
        stratify=y_train_val
    )
    
    logger.info(f"Dataset split: Train={len(X_train)}, Val={len(X_val)}, Test={len(X_test)}")
    
    return X_train, X_val, X_test, y_train, y_val, y_test