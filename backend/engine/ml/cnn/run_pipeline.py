"""
Complete end-to-end pipeline for CNN tampering detection.
1. Train model
2. Evaluate on test set
3. Generate report
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..'))

import argparse
from datetime import datetime
from backend.engine.ml.cnn import (
    train_model,
    run_full_evaluation,
    get_model_summary,
    LightweightCNN
)
import torch


def main():
    parser = argparse.ArgumentParser(
        description='Complete CNN Tampering Detection Pipeline'
    )
    parser.add_argument('--max-images', type=int, default=None,
                       help='Max images per class (default: all)')
    parser.add_argument('--epochs', type=int, default=25,
                       help='Number of epochs (default: 25)')
    parser.add_argument('--batch-size', type=int, default=32,
                       help='Batch size (default: 32)')
    parser.add_argument('--skip-train', action='store_true',
                       help='Skip training, only evaluate existing model')
    parser.add_argument('--skip-eval', action='store_true',
                       help='Skip evaluation after training')
    
    args = parser.parse_args()
    
    print("\n" + "=" * 70)
    print("  CNN FORGERY DETECTION - COMPLETE PIPELINE")
    print("=" * 70)
    print(f"Started at: {datetime.now()}")
    print("=" * 70)
    
    # Override config if needed
    from backend.engine.ml.cnn import config
    if args.epochs != config.EPOCHS:
        config.EPOCHS = args.epochs
    if args.batch_size != config.BATCH_SIZE:
        config.BATCH_SIZE = args.batch_size
    
    # Step 1: Training
    if not args.skip_train:
        print("\n[STEP 1] TRAINING CNN MODEL")
        print("-" * 70)
        model, history = train_model(
            max_images_per_class=args.max_images
        )
        
        # Print summary
        print("\n" + "=" * 70)
        print("  MODEL ARCHITECTURE")
        print("=" * 70)
        print(get_model_summary(model))
    else:
        print("\n[STEP 1] SKIPPED TRAINING")
        model = LightweightCNN()
        checkpoint = torch.load(config.MODEL_SAVE_PATH, map_location='cpu')
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Model loaded from: {config.MODEL_SAVE_PATH}")
    
    # Step 2: Evaluation
    if not args.skip_eval:
        print("\n[STEP 2] EVALUATION")
        print("-" * 70)
        metrics = run_full_evaluation(
            max_images_per_class=args.max_images
        )
        
        # Final summary
        print("\n" + "=" * 70)
        print("  FINAL RESULTS SUMMARY")
        print("=" * 70)
        print(f"  Test Accuracy:          {metrics['accuracy']:.2%}")
        print(f"  Tampered Recall:        {metrics['recall']:.2%}  ← PRIMARY")
        print(f"  Precision:              {metrics['precision']:.2%}")
        print(f"  F1-Score:               {metrics['f1']:.2%}")
        print(f"  ROC AUC:                {metrics['roc_auc']:.3f}")
        print(f"  Confusion Matrix:       TN={metrics['tn']}, FP={metrics['fp']}")
        print(f"                          FN={metrics['fn']}, TP={metrics['tp']}")
        print("=" * 70)
        
        # Save summary to file
        summary_path = os.path.join(
            os.path.dirname(config.MODEL_SAVE_PATH),
            'final_summary.txt'
        )
        with open(summary_path, 'w') as f:
            f.write("CNN TAMPERING DETECTION - FINAL RESULTS\n")
            f.write("=" * 70 + "\n\n")
            f.write(f"Date: {datetime.now()}\n")
            f.write(f"Model: LightweightCNN\n")
            f.write(f"Total Parameters: {sum(p.numel() for p in model.parameters()):,}\n\n")
            f.write(f"Accuracy:    {metrics['accuracy']:.4f}\n")
            f.write(f"Precision:   {metrics['precision']:.4f}\n")
            f.write(f"Recall:      {metrics['recall']:.4f}\n")
            f.write(f"F1-Score:    {metrics['f1']:.4f}\n")
            f.write(f"ROC AUC:     {metrics['roc_auc']:.4f}\n")
            f.write(f"PR AUC:      {metrics['pr_auc']:.4f}\n\n")
            f.write(f"Confusion Matrix:\n")
            f.write(f"  TN={metrics['tn']}, FP={metrics['fp']}\n")
            f.write(f"  FN={metrics['fn']}, TP={metrics['tp']}\n")
        
        print(f"\nSummary saved to: {summary_path}")
    else:
        print("\n[STEP 2] EVALUATION SKIPPED")
    
    print(f"\nCompleted at: {datetime.now()}")
    print("=" * 70)
    

if __name__ == "__main__":
    main()
