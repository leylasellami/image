"""
Dataset Loader for CASIA 2.0
Loads images and creates patch-based dataset
"""

import os
import cv2
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.model_selection import train_test_split
import numpy as np
from pathlib import Path
from .config import (
    AUTHENTIC_DIR, TAMPERED_DIR,
    IMAGE_SIZE, PATCH_SIZE,
    TRAIN_RATIO, VAL_RATIO, TEST_RATIO,
    RANDOM_SEED, BATCH_SIZE
)

class CASIAPatchDataset(Dataset):
    """Dataset that extracts patches from images with their labels"""

    def __init__(self, image_paths, labels, augment=False):
        """
        Args:
            image_paths: List of image file paths
            labels: List of corresponding labels (0=authentic, 1=tampered)
            augment: Whether to apply data augmentation
        """
        self.image_paths = image_paths
        self.labels = labels
        self.augment = augment

        # Define augmentation pipeline (safe augmentations only)
        if self.augment:
            self.transform = transforms.Compose([
                transforms.ToPILImage(),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.RandomRotation(degrees=15),
                transforms.ColorJitter(
                    brightness=0.2,
                    contrast=0.2
                ),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                )
            ])
        else:
            self.transform = transforms.Compose([
                transforms.ToPILImage(),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                )
            ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        # Load image
        img_path = self.image_paths[idx]
        image = cv2.imread(str(img_path))
        if image is None:
            raise ValueError(f"Failed to load image: {img_path}")

        # Convert BGR to RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Resize to IMAGE_SIZE
        image = cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE))

        # Extract patches
        patches = self._extract_patches(image)  # Shape: (16, 64, 64, 3)

        # Convert to tensor and normalize
        patches_tensor = []
        for patch in patches:
            patch_tensor = self.transform(patch)
            patches_tensor.append(patch_tensor)

        patches_tensor = torch.stack(patches_tensor)  # Shape: (16, 3, 64, 64)

        label = torch.tensor(self.labels[idx], dtype=torch.float32)

        return patches_tensor, label

    def _extract_patches(self, image):
        """Extract non-overlapping patches from image"""
        patches = []
        for y in range(0, IMAGE_SIZE, PATCH_SIZE):
            for x in range(0, IMAGE_SIZE, PATCH_SIZE):
                patch = image[y:y+PATCH_SIZE, x:x+PATCH_SIZE]
                patches.append(patch)
        return patches

def load_dataset_paths():
    """
    Load all image paths and labels from CASIA 2.0 directory
    Returns:
        image_paths: list of Path objects
        labels: list of integers (0=authentic, 1=tampered)
    """
    image_paths = []
    labels = []

    # Load authentic images (label 0)
    if AUTHENTIC_DIR.exists():
        for img_file in AUTHENTIC_DIR.glob("*.*"):
            if img_file.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']:
                image_paths.append(img_file)
                labels.append(0)
        print(f"Loaded {len(image_paths)} authentic images")
    else:
        print(f"Warning: Authentic directory not found: {AUTHENTIC_DIR}")

    # Load tampered images (label 1)
    tp_count = 0
    if TAMPERED_DIR.exists():
        for img_file in TAMPERED_DIR.glob("*.*"):
            if img_file.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']:
                image_paths.append(img_file)
                labels.append(1)
                tp_count += 1
        print(f"Loaded {tp_count} tampered images")
    else:
        print(f"Warning: Tampered directory not found: {TAMPERED_DIR}")

    print(f"Total images: {len(image_paths)}")
    return image_paths, labels

def create_dataloaders():
    """
    Create train, validation, and test dataloaders
    Returns:
        train_loader, val_loader, test_loader
    """
    # Load all image paths and labels
    image_paths, labels = load_dataset_paths()

    if len(image_paths) == 0:
        raise ValueError("No images found in dataset directories")

    # Split: Train (70%), Val (15%), Test (15%)
    # First split: Train+Val vs Test
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        image_paths, labels,
        test_size=TEST_RATIO,
        stratify=labels,
        random_state=RANDOM_SEED
    )

    # Second split: Train vs Val
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val,
        test_size=VAL_RATIO/(TRAIN_RATIO+VAL_RATIO),
        stratify=y_train_val,
        random_state=RANDOM_SEED
    )

    print(f"\nDataset split:")
    print(f"  Train: {len(X_train)} images")
    print(f"  Val:   {len(X_val)} images")
    print(f"  Test:  {len(X_test)} images")

    # Create datasets
    train_dataset = CASIAPatchDataset(X_train, y_train, augment=True)
    val_dataset = CASIAPatchDataset(X_val, y_val, augment=False)
    test_dataset = CASIAPatchDataset(X_test, y_test, augment=False)

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,  # Set to 0 for Windows compatibility
        pin_memory=True if torch.cuda.is_available() else False
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=True if torch.cuda.is_available() else False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=True if torch.cuda.is_available() else False
    )

    return train_loader, val_loader, test_loader

if __name__ == "__main__":
    # Test dataset loading
    print("Testing dataset loader...")
    try:
        train_loader, val_loader, test_loader = create_dataloaders()
        print("\nSample batch:")
        for patches, labels in train_loader:
            print(f"Patches shape: {patches.shape}")  # (B, 16, 3, 64, 64)
            print(f"Labels shape: {labels.shape}")
            break
        print("\nDataset loader test passed!")
    except Exception as e:
        print(f"Error: {e}")
