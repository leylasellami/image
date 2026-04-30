#!/usr/bin/env python3
"""
Installation script for CNN module dependencies.
Run: python install_cnn.py
"""
import sys
import subprocess
import platform

def main():
    print("=" * 70)
    print("  CNN Module - Dependency Installation")
    print("=" * 70)
    
    requirements = [
        "torch>=2.0.0",
        "torchvision>=0.15.0",
        "scikit-learn>=1.3.0",
        "opencv-python>=4.8.0",
        "matplotlib>=3.7.0",
        "seaborn>=0.12.0",
        "tqdm>=4.65.0",
        "scipy>=1.11.0",
        "numpy>=1.24.0",
        "Pillow>=10.0.0"
    ]
    
    print("\nThe following packages will be installed:")
    for req in requirements:
        print(f"  • {req}")
    
    response = input("\nProceed with installation? [y/N]: ").strip().lower()
    if response not in ['y', 'yes']:
        print("Installation cancelled.")
        return
    
    print("\nInstalling packages...")
    
    # Use pip
    cmd = [sys.executable, "-m", "pip", "install"] + requirements
    
    try:
        subprocess.check_call(cmd)
        print("\n✓ All dependencies installed successfully!")
        print("\nTo test the installation:")
        print("  python backend/engine/ml/cnn/test_cnn.py")
        print("\nTo train the model:")
        print("  python backend/engine/ml/cnn/train_complete.py")
        
    except subprocess.CalledProcessError as e:
        print(f"\n✗ Installation failed: {e}")
        print("\nTry installing manually:")
        print(f"  pip install {' '.join(requirements)}")


if __name__ == "__main__":
    main()
