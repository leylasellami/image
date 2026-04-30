"""
Improved ML training with feature cleaning and evaluation.
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold, mutual_info_classif
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import (
    classification_report, accuracy_score, precision_score, 
    recall_score, f1_score, confusion_matrix
)
from sklearn.utils import shuffle

from backend.engine.ml.training.dataset_loader import load_dataset
from backend.engine.ml.features.feature_extractor import extract_features, FEATURE_NAMES


def load_and_extract_features(dataset_path, max_samples=2000):
    """Load dataset and extract features."""
    dataset = load_dataset(dataset_path)
    dataset = shuffle(dataset, random_state=42)
    
    if max_samples > 0:
        dataset = dataset[:max_samples]
    
    X, y = [], []
    failed = 0
    
    for image_path, label in dataset:
        try:
            features = extract_features(image_path)
            X.append(features)
            y.append(label)
        except Exception as e:
            failed += 1
    
    X = np.array(X)
    y = np.array(y)
    
    print(f"Extracted: {len(X)} samples, Failed: {failed}")
    print(f"Feature dimension: {X.shape[1]}")
    
    return X, y


def clean_features(X, y, variance_threshold=0.001, correlation_threshold=0.85):
    """Clean features: remove constant and highly correlated."""
    print("\n=== Feature Cleaning ===")
    print(f"Original features: {X.shape[1]}")
    
    var_selector = VarianceThreshold(threshold=variance_threshold)
    X_var = var_selector.fit_transform(X)
    print(f"After variance filter: {X_var.shape[1]}")
    
    df = pd.DataFrame(X_var)
    corr_matrix = df.corr()
    
    to_drop = set()
    for i in range(len(corr_matrix.columns)):
        for j in range(i):
            if abs(corr_matrix.iloc[i, j]) > correlation_threshold:
                to_drop.add(i)
    
    if to_drop:
        cols_to_keep = [i for i in range(X_var.shape[1]) if i not in to_drop]
        X_clean = X_var[:, cols_to_keep]
        print(f"After correlation filter: {X_clean.shape[1]}")
    else:
        X_clean = X_var
        print("No highly correlated features found")
    
    return X_clean


def select_top_features(X, y, top_k=18):
    """Select top K features using RandomForest importance."""
    print(f"\n=== Feature Selection (top {top_k}) ===")
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X_scaled, y)
    
    importances = rf.feature_importances_
    indices = np.argsort(importances)[::-1][:top_k]
    
    X_selected = X_scaled[:, indices]
    
    print(f"Selected features: {X_selected.shape[1]}")
    print(f"Top features indices: {indices}")
    
    return X_selected, indices, scaler


def evaluate_model(model, X, y, model_name="RandomForest"):
    """Comprehensive cross-validation evaluation."""
    print(f"\n=== {model_name} Evaluation ===")
    
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    accuracies = []
    precisions = []
    recalls = []
    f1s = []
    conf_matrices = []
    
    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), 1):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)
        
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        accuracies.append(accuracy_score(y_test, y_pred))
        precisions.append(precision_score(y_test, y_pred, average='weighted', zero_division=0))
        recalls.append(recall_score(y_test, y_pred, average='weighted', zero_division=0))
        f1s.append(f1_score(y_test, y_pred, average='weighted', zero_division=0))
        conf_matrices.append(confusion_matrix(y_test, y_pred))
    
    print("\n--- Cross-Validation Results ---")
    print(f"Accuracy:  {np.mean(accuracies):.4f} (+/- {np.std(accuracies):.4f})")
    print(f"Precision: {np.mean(precisions):.4f} (+/- {np.std(precisions):.4f})")
    print(f"Recall:   {np.mean(recalls):.4f} (+/- {np.std(recalls):.4f})")
    print(f"F1-Score: {np.mean(f1s):.4f} (+/- {np.std(f1s):.4f})")
    
    avg_cm = np.mean(conf_matrices, axis=0)
    print(f"\nAverage Confusion Matrix:")
    print(f"           Predicted")
    print(f"           Auth  Tamp")
    print(f"Actual Auth {avg_cm[0,0]:.0f}   {avg_cm[0,1]:.0f}")
    print(f"       Tamp {avg_cm[1,0]:.0f}   {avg_cm[1,1]:.0f}")
    
    tamper_recall = avg_cm[1,1] / (avg_cm[1,0] + avg_cm[1,1]) if (avg_cm[1,0] + avg_cm[1,1]) > 0 else 0
    print(f"\nTampered Recall: {tamper_recall:.4f}")
    
    return {
        'accuracy': np.mean(accuracies),
        'accuracy_std': np.std(accuracies),
        'precision': np.mean(precisions),
        'recall': np.mean(recalls),
        'f1': np.mean(f1s),
        'tamper_recall': tamper_recall,
        'confusion_matrix': avg_cm
    }


def main():
    print("=" * 60)
    print("IMPROVED ML TRAINING PIPELINE")
    print("=" * 60)
    
    print("\n[1] Loading data...")
    X, y = load_and_extract_features(
        "backend/engine/ml/dataset/CASIA2.0_revised",
        max_samples=2000
    )
    
    print(f"\nClass distribution:")
    print(f"  Authentic (0): {np.sum(y == 0)}")
    print(f"  Tampered (1): {np.sum(y == 1)}")
    
    print("\n[2] Cleaning features...")
    X_clean = clean_features(X, y)
    
    print("\n[3] Evaluating models...")
    
    rf_results = evaluate_model(
        RandomForestClassifier(
            n_estimators=300,
            max_depth=25,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            class_weight='balanced',
            n_jobs=-1
        ),
        X_clean,
        y,
        "RandomForest (tuned)"
    )
    
    print("\n" + "=" * 60)
    print("FINAL SUMMARY")
    print("=" * 60)
    print(f"Final feature dimension: {X_clean.shape[1]}")
    print(f"Accuracy: {rf_results['accuracy']:.4f}")
    print(f"Tampered Recall: {rf_results['tamper_recall']:.4f}")
    
    return rf_results


if __name__ == "__main__":
    main()