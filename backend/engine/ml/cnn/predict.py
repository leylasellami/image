"""
Prediction Module
Single image inference with patch aggregation and threshold optimization
"""

import torch
import cv2
import numpy as np
from pathlib import Path
from typing import Tuple

from .model import TamperingCNN
from .patch_extractor import extract_patches
from .preprocessing import load_and_preprocess_image
from .config import (
    DEVICE, BEST_MODEL_PATH,
    USE_FORENSIC_FEATURES, PATCH_AGGREGATION, TOP_K_PATCHES,
    OPTIMAL_THRESHOLD_PATH
)

def patch_aggregate(patches_probs, method='max_mean'):
    """Aggregate patch probabilities to image-level score"""
    if method == 'mean':
        return patches_probs.mean()
    elif method == 'max_mean':
        return 0.5 * patches_probs.max() + 0.5 * patches_probs.mean()
    elif method == 'topk':
        k = min(TOP_K_PATCHES, len(patches_probs))
        topk_vals, _ = torch.topk(patches_probs, k)
        return topk_vals.mean()
    else:
        raise ValueError(f"Unknown aggregation: {method}")

class CNNPredictor:
    """Wrapper for CNN inference on full images"""

    def __init__(self, model_path=BEST_MODEL_PATH):
        """
        Args:
            model_path: Path to saved model checkpoint
        """
        self.device = DEVICE
        self.model = TamperingCNN(use_forensic=USE_FORENSIC_FEATURES)
        self.load_model(model_path)

        # Load optimal threshold if available
        self.threshold = 0.5
        if OPTIMAL_THRESHOLD_PATH.exists():
            with open(OPTIMAL_THRESHOLD_PATH, 'r') as f:
                self.threshold = float(f.read().strip())
            print(f"[INFO] Using optimal threshold: {self.threshold:.3f}")
        else:
            print("[INFO] Using default threshold 0.5 (no optimal found)")

    def load_model(self, model_path):
        """Load trained model weights"""
        if not Path(model_path).exists():
            raise FileNotFoundError(f"Model not found: {model_path}")

        try:
            # PyTorch 2.6+ requires explicit weights_only=False for checkpoints with numpy arrays
            checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        except TypeError:
            # Fallback for older PyTorch versions
            checkpoint = torch.load(model_path, map_location=self.device)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()
        print(f"Model loaded from {model_path}")

    @torch.no_grad()
    def predict_image(self, image_path: str | Path) -> Tuple[float, str]:
        """
        Predict tampering probability for a single image

        Process:
        1. Load and resize image to 256x256
        2. Extract 16 patches (64x64 each)
        3. Run CNN on each patch
        4. Aggregate patch probabilities using configured method
        5. Apply threshold → final label

        Args:
            image_path: Path to image file

        Returns:
            probability: Tampered probability (0-1)
            label: "Tampered" or "Authentic"
        """
        # Load and preprocess
        image = load_and_preprocess_image(image_path)  # (256, 256, 3) RGB

        # Extract patches
        patches = extract_patches(image)  # (16, 64, 64, 3)

        # Convert to tensor
        import torchvision.transforms as T
        transform = T.Compose([
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406],
                       std=[0.229, 0.224, 0.225])
        ])

        patches_tensor = torch.stack([
            transform(patch) for patch in patches
        ]).to(self.device)  # (16, 3, 64, 64)

        # Predict on patches
        patch_probs = self.model(patches_tensor).cpu().numpy().flatten()  # (16,)

        # Aggregate using configured method
        patch_probs_torch = torch.from_numpy(patch_probs)
        image_prob_torch = patch_aggregate(patch_probs_torch, method=PATCH_AGGREGATION)
        image_prob = float(image_prob_torch.item())

        # Apply threshold
        label = "Tampered" if image_prob >= self.threshold else "Authentic"

        return image_prob, label

    @torch.no_grad()
    def predict_batch(self, image_paths: list) -> list:
        """
        Predict on multiple images

        Returns:
            List of (probability, label) tuples
        """
        results = []
        for img_path in image_paths:
            prob, label = self.predict_image(img_path)
            results.append((prob, label))
        return results

    def get_patch_predictions(self, image_path: str | Path) -> Tuple[float, np.ndarray, str]:
        """Detailed prediction with per-patch probabilities"""
        image = load_and_preprocess_image(image_path)
        patches = extract_patches(image)

        import torchvision.transforms as T
        transform = T.Compose([
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406],
                       std=[0.229, 0.224, 0.225])
        ])

        patches_tensor = torch.stack([transform(p) for p in patches]).to(self.device)
        with torch.no_grad():
            patch_probs = self.model(patches_tensor).cpu().numpy().flatten()

        image_prob_torch = patch_aggregate(torch.from_numpy(patch_probs), method=PATCH_AGGREGATION)
        image_prob = float(image_prob_torch.item())
        label = "Tampered" if image_prob >= self.threshold else "Authentic"

        return image_prob, patch_probs, label

def quick_test(model_path=None):
    if model_path is None:
        model_path = BEST_MODEL_PATH
    predictor = CNNPredictor(model_path)
    from .config import AUTHENTIC_DIR, TAMPERED_DIR
    au_files = list(AUTHENTIC_DIR.glob("*.jpg"))[:1]
    tp_files = list(TAMPERED_DIR.glob("*.jpg"))[:1]
    print("\nQuick Test:")
    print("-" * 60)
    if au_files:
        prob, label = predictor.predict_image(au_files[0])
        print(f"Authentic image:  prob={prob:.4f} -> {label}")
    if tp_files:
        prob, label = predictor.predict_image(tp_files[0])
        print(f"Tampered image:   prob={prob:.4f} -> {label}")
    print("-" * 60)

if __name__ == "__main__":
    print("CNN Inference Module")
    print("Usage: from .predict import CNNPredictor")
    print("       predictor = CNNPredictor()")
    print("       prob, label = predictor.predict_image('path/to/image.jpg')")
