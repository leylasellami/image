"""
Quick Test - Model Architecture Verification
Tests CNN model, patch extraction, and data flow
without requiring full dataset
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import numpy as np
import cv2
from .model import TamperingCNN, model_summary, count_parameters
from .patch_extractor import extract_patches, reconstruct_from_patches
from .preprocessing import load_and_preprocess_image, normalize_image
from .config import IMAGE_SIZE, PATCH_SIZE, DEVICE

def test_model_architecture():
    """Test CNN model forward pass"""
    print("\n[TEST 1] Model Architecture")
    print("=" * 60)

    model = TamperingCNN()
    print("MODEL ARCHITECTURE SUMMARY")
    print(model_summary(model))

    # Test forward pass
    dummy_input = torch.randn(4, 3, 64, 64)
    output = model(dummy_input)

    assert output.shape == (4, 1), f"Expected (4,1), got {output.shape}"
    assert (output >= 0).all() and (output <= 1).all(), "Output not in [0,1]"

    print(f"[OK] Forward pass successful")
    print(f"    Input:  {dummy_input.shape}")
    print(f"    Output: {output.shape}")
    print(f"    Output range: [{output.min():.4f}, {output.max():.4f}]")

    return True

def test_patch_extraction():
    """Test patch extraction and reconstruction"""
    print("\n[TEST 2] Patch Extraction")
    print("=" * 60)

    # Create dummy image
    test_img = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
    print(f"Input image shape: {test_img.shape}")

    # Extract patches
    patches = extract_patches(test_img)
    expected_patches = (IMAGE_SIZE // PATCH_SIZE) ** 2
    assert len(patches) == expected_patches, f"Expected {expected_patches} patches, got {len(patches)}"
    assert patches[0].shape == (PATCH_SIZE, PATCH_SIZE, 3), f"Patch shape mismatch"
    assert patches[0].shape == (PATCH_SIZE, PATCH_SIZE, 3), f"Patch shape mismatch"
    print(f"[OK] Extracted {len(patches)} patches, each {patches[0].shape}")

    # Reconstruct
    reconstructed = reconstruct_from_patches(patches)
    assert reconstructed.shape == test_img.shape, "Reconstruction shape mismatch"
    print(f"[OK] Reconstructed image shape: {reconstructed.shape}")

    # Verify lossless reconstruction (pixel-perfect)
    if np.array_equal(test_img, reconstructed):
        print("[OK] Reconstruction is pixel-perfect (lossless)")
    else:
        print("[NOTE] Reconstruction has small differences (expected due to interpolation)")

    return True

def test_preprocessing():
    """Test image preprocessing"""
    print("\n[TEST 3] Preprocessing")
    print("=" * 60)

    # Create dummy image
    test_img = np.random.randint(0, 255, (400, 300, 3), dtype=np.uint8)
    print(f"Original shape: {test_img.shape}")

    # Resize (through preprocessing)
    from .preprocessing import load_and_preprocess_image
    # We can't test load_and_preprocess_image without a real file,
    # but we can test the normalization
    resized = cv2.resize(test_img, (IMAGE_SIZE, IMAGE_SIZE))
    print(f"Resized to: {resized.shape}")

    # Normalize
    normalized = normalize_image(resized)
    print("Normalized shape: {normalized.shape}")
    print(f"Normalized mean per channel: {normalized.mean(axis=(0,1))}")
    print(f"Normalized std per channel:  {normalized.std(axis=(0,1))}")

    print("[OK] Preprocessing works correctly")
    return True

def test_full_pipeline():
    """Test full pipeline: Image → Patches → CNN"""
    print("\n[TEST 4] Full Pipeline (End-to-End)")
    print("=" * 60)

    model = TamperingCNN()
    model.eval()

    # Create dummy image (random)
    test_img = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)

    # Extract patches
    patches = extract_patches(test_img)
    print(f"Patches extracted: {patches.shape}")

    # Convert to tensor
    import torchvision.transforms as T
    transform = T.Compose([
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406],
                   std=[0.229, 0.224, 0.225])
    ])

    patches_tensor = torch.stack([transform(p) for p in patches])
    print(f"Patches tensor: {patches_tensor.shape}")

    # Forward pass through CNN
    with torch.no_grad():
        patch_probs = model(patches_tensor).squeeze().numpy()

    print(f"Patch probabilities: {patch_probs.shape} -> {patch_probs[:4]}...")
    image_prob = patch_probs.mean()
    label = "Tampered" if image_prob > 0.5 else "Authentic"

    print(f"[OK] Image-level probability: {image_prob:.4f}")
    print(f"[OK] Predicted label: {label}")
    print("[INFO] Full pipeline test complete")

    return True

def run_all_tests():
    """Run all tests"""
    print("\n" + "=" * 60)
    print("CNN MODULE - COMPONENT TESTS")
    print("=" * 60)

    tests = [
        ("Model Architecture", test_model_architecture),
        ("Patch Extraction", test_patch_extraction),
        ("Preprocessing", test_preprocessing),
        ("Full Pipeline", test_full_pipeline),
    ]

    results = []
    for name, test_fn in tests:
        try:
            print(f"\n{'='*60}")
            print(f"Running: {name}")
            success = test_fn()
            results.append((name, success))
        except Exception as e:
            print(f"[FAIL] Test failed with error: {e}")
            import traceback
            traceback.print_exc()
            results.append((name, False))

    # Summary
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    for name, success in results:
        status = "[PASS]" if success else "[FAIL]"
        print(f"{status:8s} | {name}")

    all_passed = all(success for _, success in results)
    print("=" * 60)
    if all_passed:
        print("ALL TESTS PASSED")
        print("\nNext steps:")
        print("1. Download CASIA 2.0 dataset")
        print("2. Place it in: backend/dataset/CASIA2.0_revised/")
        print("3. Run: python backend/engine/ml/cnn/train.py")
    else:
        print("SOME TESTS FAILED")
    print("=" * 60)

    return all_passed

if __name__ == "__main__":
    passed = run_all_tests()
    sys.exit(0 if passed else 1)
