"""
Comprehensive test suite for CNN module.
Tests all components in isolation and integration.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..'))

import unittest
import tempfile
import shutil
import numpy as np
import torch
from PIL import Image

from backend.engine.ml.cnn import (
    config,
    LightweightCNN,
    CASIA2Dataset,
    extract_patches_single,
    reconstruct_from_patches,
    get_train_transforms,
    get_val_transforms,
    PatchDataset,
    count_parameters
)


class TestLightweightCNN(unittest.TestCase):
    """Test CNN model architecture."""
    
    def test_model_creation(self):
        """Test model can be created."""
        model = LightweightCNN()
        self.assertIsNotNone(model)
    
    def test_forward_pass(self):
        """Test forward pass with batch."""
        model = LightweightCNN()
        model.eval()
        
        # Test with batch size 4
        x = torch.randn(4, 3, 64, 64)
        with torch.no_grad():
            out = model(x)
        
        self.assertEqual(out.shape, (4, 1))
        self.assertTrue(torch.all(out >= 0) and torch.all(out <= 1))
    
    def test_parameter_count(self):
        """Test parameter counting."""
        model = LightweightCNN()
        total = count_parameters(model)
        # Should be around 1.1 million
        self.assertGreater(total, 1_000_000)
        self.assertLess(total, 2_000_000)
    
    def test_single_image(self):
        """Test with single image."""
        model = LightweightCNN()
        model.eval()
        
        x = torch.randn(1, 3, 64, 64)
        with torch.no_grad():
            out = model(x)
        
        self.assertEqual(out.shape, (1, 1))


class TestPatchExtraction(unittest.TestCase):
    """Test patch extraction utilities."""
    
    def setUp(self):
        """Create test image."""
        self.test_img = np.random.randint(0, 256, (128, 128, 3), dtype=np.uint8)
    
    def test_extract_patches(self):
        """Test patch extraction."""
        patches = extract_patches_single(self.test_img, patch_size=64, stride=32)
        
        # Should get 9 patches: (0,0), (0,32), (0,64), (32,0), ... (64,64)
        self.assertEqual(len(patches), 9)
        self.assertEqual(patches[0].shape, (64, 64, 3))
    
    def test_extract_patches_no_overlap(self):
        """Test non-overlapping patches."""
        patches = extract_patches_single(self.test_img, patch_size=64, stride=64)
        self.assertEqual(len(patches), 4)
    
    def test_reconstruct(self):
        """Test patch reconstruction."""
        patches = extract_patches_single(self.test_img, patch_size=64, stride=64)
        recon = reconstruct_from_patches(
            patches, 
            (128, 128),
            patch_size=64,
            stride=64
        )
        self.assertEqual(recon.shape, (128, 128, 3))
    
    def test_small_image(self):
        """Test with image smaller than patch size."""
        small_img = np.random.randint(0, 256, (32, 32, 3), dtype=np.uint8)
        patches = extract_patches_single(small_img, patch_size=64, stride=32)
        self.assertEqual(len(patches), 1)
        self.assertEqual(patches[0].shape, (64, 64, 3))


class TestDatasetLoader(unittest.TestCase):
    """Test CASIA2 dataset loader."""
    
    def setUp(self):
        """Create temporary dataset structure."""
        self.tmpdir = tempfile.mkdtemp()
        
        # Create Au and Tp directories
        os.makedirs(os.path.join(self.tmpdir, 'Au'))
        os.makedirs(os.path.join(self.tmpdir, 'Tp'))
        
        # Create 5 dummy images each
        for i in range(5):
            img = Image.fromarray(
                np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)
            )
            img.save(os.path.join(self.tmpdir, 'Au', f'au_{i:03d}.jpg'))
            img.save(os.path.join(self.tmpdir, 'Tp', f'tp_{i:03d}.jpg'))
        
        self.dataset = CASIA2Dataset(
            dataset_root=self.tmpdir,
            patch_size=64,
            stride=32
        )
    
    def tearDown(self):
        """Clean up temp directory."""
        shutil.rmtree(self.tmpdir)
    
    def test_dataset_loading(self):
        """Test image list loading."""
        self.assertEqual(len(self.dataset.samples), 10)
    
    def test_patch_extraction(self):
        """Test patch extraction from dataset."""
        patches = self.dataset.prepare_dataset(max_images_per_class=2)
        self.assertGreater(len(patches), 0)
        
        # Check patch format
        patch, label = patches[0]
        self.assertEqual(patch.shape, (64, 64, 3))
        self.assertIn(label, [0, 1])
    
    def test_stratified_split(self):
        """Test stratified splitting."""
        patches = self.dataset.prepare_dataset(max_images_per_class=2)
        train, val, test = stratified_split(patches, train_ratio=0.6, val_ratio=0.2, test_ratio=0.2)
        
        # Check proportions (approximately)
        total = len(patches)
        self.assertAlmostEqual(len(train)/total, 0.6, delta=0.1)
        self.assertAlmostEqual(len(val)/total, 0.2, delta=0.1)
        self.assertAlmostEqual(len(test)/total, 0.2, delta=0.1)
        
        # Check no overlap
        all_ids = set(range(len(patches)))
        # Can't easily check overlap with actual patches, but can check distribution
        # Labels should be balanced in each set
        train_labels = [l for _, l in train]
        val_labels = [l for _, l in val]
        test_labels = [l for _, l in test]
        
        # All should have both classes
        self.assertIn(0, train_labels)
        self.assertIn(1, train_labels)
        self.assertIn(0, val_labels)
        self.assertIn(1, val_labels)


class TestTransforms(unittest.TestCase):
    """Test data transformations."""
    
    def test_train_transforms(self):
        """Test training augmentations."""
        transform = get_train_transforms()
        
        img = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)
        tensor = transform(img)
        
        self.assertEqual(tensor.shape, (3, 64, 64))
        self.assertIsInstance(tensor, torch.Tensor)
    
    def test_val_transforms(self):
        """Test validation transforms (no augmentation)."""
        transform = get_val_transforms()
        img = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)
        tensor = transform(img)
        
        self.assertEqual(tensor.shape, (3, 64, 64))
    
    def test_denormalize(self):
        """Test denormalization."""
        from backend.engine.ml.cnn.preprocessing import denormalize_tensor
        
        # Create normalized tensor (random in [0,1])
        tensor = torch.rand(3, 64, 64)
        img_array = denormalize_tensor(tensor)
        
        self.assertEqual(img_array.shape, (64, 64, 3))
        self.assertEqual(img_array.dtype, np.uint8)
        self.assertTrue(img_array.min() >= 0 and img_array.max() <= 255)


class TestModelIntegration(unittest.TestCase):
    """Integration test for full pipeline."""
    
    def setUp(self):
        """Create synthetic dataset."""
        self.tmpdir = tempfile.mkdtemp()
        os.makedirs(os.path.join(self.tmpdir, 'Au'))
        os.makedirs(os.path.join(self.tmpdir, 'Tp'))
        
        # Create tiny images
        for i in range(3):
            img = Image.fromarray(
                np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)
            )
            img.save(os.path.join(self.tmpdir, 'Au', f'au_{i}.jpg'))
            img.save(os.path.join(self.tmpdir, 'Tp', f'tp_{i}.jpg'))
    
    def tearDown(self):
        shutil.rmtree(self.tmpdir)
    
    def test_small_training_run(self):
        """Test training on tiny dataset."""
        from backend.engine.ml.cnn import config as cnn_config
        
        # Override config for quick test
        original_dataset = cnn_config.DATASET_ROOT
        cnn_config.DATASET_ROOT = self.tmpdir
        cnn_config.EPOCHS = 2
        cnn_config.BATCH_SIZE = 4
        
        try:
            model, history = train_model(max_images_per_class=2)
            
            # Check history
            self.assertIn('train_loss', history)
            self.assertIn('val_loss', history)
            self.assertEqual(len(history['train_loss']), 2)  # 2 epochs
            
            # Check model file exists
            self.assertTrue(os.path.exists(cnn_config.MODEL_SAVE_PATH))
            
        finally:
            # Restore config
            cnn_config.DATASET_ROOT = original_dataset
    
    def test_prediction(self):
        """Test prediction on sample image."""
        from backend.engine.ml.cnn.predict import CNNPredictor
        
        # Create fake model checkpoint for loading
        model = LightweightCNN()
        checkpoint_path = os.path.join(self.tmpdir, 'test_model.pth')
        torch.save({'model_state_dict': model.state_dict()}, checkpoint_path)
        
        # Test predictor
        predictor = CNNPredictor(model_path=checkpoint_path)
        
        # Create test image
        test_img = np.random.randint(0, 256, (200, 200, 3), dtype=np.uint8)
        result = predictor.predict_single_image(test_img)
        
        self.assertIn('tampered_probability', result)
        self.assertIn('is_tampered', result)
        self.assertIn('confidence', result)
        self.assertGreaterEqual(result['tampered_probability'], 0.0)
        self.assertLessEqual(result['tampered_probability'], 1.0)


if __name__ == '__main__':
    print("Running CNN module tests...")
    print("=" * 70)
    
    # Run tests
    unittest.main(verbosity=2)
