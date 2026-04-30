"""
Complete training script with comprehensive logging.
Run this to train the CNN model on CASIA 2.0 dataset.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..'))

import argparse
from backend.engine.ml.cnn import train_model, run_full_evaluation


def main():
    parser = argparse.ArgumentParser(
        description='Train CNN for image tampering detection'
    )
    parser.add_argument('--max-images', type=int, default=None,
                       help='Max images per class (for quick testing)')
    parser.add_argument('--epochs', type=int, default=25,
                       help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=32,
                       help='Batch size')
    parser.add_argument('--lr', type=float, default=0.001,
                       help='Learning rate')
    parser.add_argument('--no-eval', action='store_true',
                       help='Skip evaluation after training')
    
    args = parser.parse_args()
    
    print("\n" + "=" * 60)
    print("  CNN TRAINING - CONFIGURATION")
    print("=" * 60)
    for k, v in vars(args).items():
        print(f"  {k}: {v}")
    print("=" * 60 + "\n")
    
    # Train
    model, history = train_model(
        max_images_per_class=args.max_images
    )
    
    print("\n" + "=" * 60)
    print("  TRAINING COMPLETED")
    print("=" * 60)
    print(f"Model saved to: backend/engine/ml/cnn/models/cnn_model.pth")
    print("=" * 60 + "\n")
    
    # Evaluate if requested
    if not args.no_eval:
        print("\nStarting evaluation...")
        metrics = run_full_evaluation(
            max_images_per_class=args.max_images
        )
        
        print("\nFINAL RESULTS:")
        print(f"  Accuracy:    {metrics['accuracy']:.2%}")
        print(f"  Tampered Recall: {metrics['recall']:.2%}  ← PRIMARY METRIC")
        print(f"  F1-Score:    {metrics['f1']:.2%}")
        print(f"  ROC AUC:     {metrics['roc_auc']:.3f}")
    else:
        print("\nEvaluation skipped (--no-eval)")


if __name__ == "__main__":
    main()
