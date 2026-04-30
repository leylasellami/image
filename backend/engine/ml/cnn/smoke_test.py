"""
Smoke Test — Quick Training Validation
Runs 2 epochs on small subset to verify pipeline
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from .dataset_loader import create_dataloaders
from .model import TamperingCNN
from .train import train_epoch, validate, EarlyStopping
from .utils import set_seed
from .config import DEVICE
import time

def smoke_test():
    """Run minimal training to verify everything works"""
    print("\n" + "="*60)
    print("SMOKE TEST — Quick Training Validation")
    print("="*60)

    set_seed(42)
    print("[1/4] Loading full dataset...")
    try:
        train_loader, val_loader, test_loader = create_dataloaders()
        print(f"[OK] Dataset loaded: {len(train_loader.dataset)} train, {len(val_loader.dataset)} val")
    except Exception as e:
        print(f"[ERROR] Dataset loading failed: {e}")
        return False

    print("[2/4] Creating model...")
    model = TamperingCNN().to(DEVICE)
    print(f"[OK] Model on {DEVICE}, params: {sum(p.numel() for p in model.parameters()):,}")

    print("[3/4] Running 2 training epochs...")
    criterion = torch.nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    try:
        for epoch in range(1, 3):  # Only 2 epochs
            print(f"\n  Epoch {epoch}/2")

            # Train
            train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, DEVICE)
            print(f"  Train  — loss: {train_loss:.4f}, acc: {train_acc:.4f}")

            # Validate
            val_loss, val_acc = validate(model, val_loader, criterion, DEVICE)
            print(f"  Val    — loss: {val_loss:.4f}, acc: {val_acc:.4f}")

        print("\n[OK] Training loop completed successfully")
    except Exception as e:
        print(f"[ERROR] Training failed: {e}")
        import traceback
        traceback.print_exc()
        return False

    print("[4/4] Smoke test PASSED")
    print("\nConclusion: CNN module is functional")
    print("Next: Run full training with python -m backend.engine.ml.cnn.train")
    return True

if __name__ == "__main__":
    success = smoke_test()
    sys.exit(0 if success else 1)
