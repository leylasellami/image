"""
Comprehensive final evaluation with optimal configuration.
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, 
    confusion_matrix, classification_report
)
from sklearn.utils import shuffle

from backend.engine.ml.training.dataset_loader import load_dataset
from backend.engine.ml.features.feature_extractor import extract_features


def load_and_extract_features(dataset_path, max_samples=2000):
    dataset = load_dataset(dataset_path)
    dataset = shuffle(dataset, random_state=42)
    if max_samples > 0:
        dataset = dataset[:max_samples]
    
    X, y = [], []
    for image_path, label in dataset:
        try:
            features = extract_features(image_path)
            X.append(features)
            y.append(label)
        except:
            pass
    
    return np.array(X), np.array(y)


def clean_features(X, variance_threshold=0.001, correlation_threshold=0.85):
    var_selector = VarianceThreshold(threshold=variance_threshold)
    X_var = var_selector.fit_transform(X)
    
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
    else:
        X_clean = X_var
    
    return X_clean


def oversample_minority(X, y, target_ratio=0.8):
    n_class0 = np.sum(y == 0)
    target_n = int(n_class0 * target_ratio)
    
    X_class1 = X[y == 1]
    y_class1 = y[y == 1]
    
    indices = np.random.RandomState(42).choice(len(X_class1), target_n, replace=True)
    X_class1_up = X_class1[indices]
    y_class1_up = y_class1[indices]
    
    X_class0 = X[y == 0]
    y_class0 = y[y == 0]
    
    X_balanced = np.vstack([X_class0, X_class1_up])
    y_balanced = np.concatenate([y_class0, y_class1_up])
    
    indices = np.random.permutation(len(X_balanced))
    return X_balanced[indices], y_balanced[indices]


def final_evaluation(X, y, threshold=0.35):
    """Final comprehensive evaluation."""
    print("\n" + "=" * 60)
    print("FINAL COMPREHENSIVE EVALUATION")
    print("=" * 60)
    
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=25,
        min_samples_split=3,
        class_weight={0: 1, 1: 3.5},
        random_state=42,
        n_jobs=-1
    )
    
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    all_y_true, all_y_pred, all_probs = [], [], []
    
    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), 1):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        X_train, y_train = oversample_minority(X_train, y_train, 0.8)
        
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)
        
        model.fit(X_train, y_train)
        
        probs = model.predict_proba(X_test)[:, 1]
        y_pred = (probs >= threshold).astype(int)
        
        all_y_true.extend(y_test)
        all_y_pred.extend(y_pred)
        all_probs.extend(probs)
        
        print(f"Fold {fold}: Test size = {len(y_test)}")
    
    all_y_true = np.array(all_y_true)
    all_y_pred = np.array(all_y_pred)
    all_probs = np.array(all_probs)
    
    print("\n--- Classification Report ---")
    print(classification_report(all_y_true, all_y_pred, 
                           target_names=['Authentic', 'Tampered']))
    
    cm = confusion_matrix(all_y_true, all_y_pred)
    print("\n--- Confusion Matrix ---")
    print(f"                  Predicted")
    print(f"               Authentic  Tampered")
    print(f"Actual Authentic  {cm[0,0]:5d}    {cm[0,1]:5d}")
    print(f"       Tampered   {cm[1,0]:5d}    {cm[1,1]:5d}")
    
    tamper_recall = cm[1,1] / (cm[1,0] + cm[1,1]) if (cm[1,0] + cm[1,1]) > 0 else 0
    auth_recall = cm[0,0] / (cm[0,0] + cm[0,1]) if (cm[0,0] + cm[0,1]) > 0 else 0
    
    print("\n--- Key Metrics ---")
    print(f"Accuracy:          {accuracy_score(all_y_true, all_y_pred):.4f}")
    print(f"Authentic Recall:   {auth_recall:.4f}")
    print(f"Tampered Recall:  {tamper_recall:.4f}")
    print(f"Precision:        {precision_score(all_y_true, all_y_pred):.4f}")
    print(f"F1-Score:         {f1_score(all_y_true, all_y_pred):.4f}")
    
    return {
        'accuracy': accuracy_score(all_y_true, all_y_pred),
        'auth_recall': auth_recall,
        'tamper_recall': tamper_recall,
        'precision': precision_score(all_y_true, all_y_pred),
        'f1': f1_score(all_y_true, all_y_pred)
    }


def main():
    print("=" * 60)
    print("FINAL ML SYSTEM IMPROVEMENT")
    print("=" * 60)
    
    print("\n[Step 1] Loading dataset...")
    X, y = load_and_extract_features("backend/engine/ml/dataset/CASIA2.0_revised", 2000)
    
    print(f"Total samples: {len(X)}")
    print(f"Authentic: {np.sum(y == 0)}")
    print(f"Tampered: {np.sum(y == 1)}")
    
    print("\n[Step 2] Feature extraction and cleaning...")
    X_clean = clean_features(X)
    print(f"Original features: 54")
    print(f"After cleaning: {X_clean.shape[1]}")
    
    print("\n[Step 3] Final evaluation with threshold = 0.35...")
    results = final_evaluation(X_clean, y, threshold=0.35)
    
    print("\n" + "=" * 60)
    print("IMPROVEMENT SUMMARY")
    print("=" * 60)
    print(f"Original Tampered Recall: ~0.13-0.19")
    print(f"New Tampered Recall:      {results['tamper_recall']:.4f}")
    print(f"Original Accuracy:       ~0.80")
    print(f"New Accuracy:            {results['accuracy']:.4f}")
    print("=" * 60)


if __name__ == "__main__":
    main()