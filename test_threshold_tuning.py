"""
Advanced model with threshold tuning and SMOTE for better tamper detection.
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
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


def oversample_minority(X, y, target_ratio=1.0):
    """More aggressive oversampling."""
    n_class0 = np.sum(y == 0)
    n_class1 = np.sum(y == 1)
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


def evaluate_with_threshold(model, X, y, use_oversample=True, threshold=0.5):
    """Evaluate with probability threshold tuning."""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    all_y_true, all_y_pred = [], []
    
    for train_idx, test_idx in skf.split(X, y):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        if use_oversample:
            X_train, y_train = oversample_minority(X_train, y_train, 0.8)
        
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)
        
        model.fit(X_train, y_train)
        
        if hasattr(model, 'predict_proba'):
            probs = model.predict_proba(X_test)[:, 1]
            y_pred = (probs >= threshold).astype(int)
        else:
            y_pred = model.predict(X_test)
        
        all_y_true.extend(y_test)
        all_y_pred.extend(y_pred)
    
    all_y_true = np.array(all_y_true)
    all_y_pred = np.array(all_y_pred)
    
    acc = accuracy_score(all_y_true, all_y_pred)
    prec = precision_score(all_y_true, all_y_pred, zero_division=0)
    rec = recall_score(all_y_true, all_y_pred, zero_division=0)
    f1 = f1_score(all_y_true, all_y_pred, zero_division=0)
    cm = confusion_matrix(all_y_true, all_y_pred)
    
    return acc, prec, rec, f1, cm


def main():
    print("=" * 60)
    print("THRESHOLD TUNING FOR BETTER TAMPER DETECTION")
    print("=" * 60)
    
    print("\n[1] Loading...")
    X, y = load_and_extract_features("backend/engine/ml/dataset/CASIA2.0_revised", 2000)
    print(f"Raw features: {X.shape[1]}")
    
    print("\n[2] Cleaning...")
    X_clean = clean_features(X)
    print(f"Clean features: {X_clean.shape[1]}")
    
    print("\n[3] Threshold tuning...")
    
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=25,
        min_samples_split=3,
        class_weight={0: 1, 1: 3.5},
        random_state=42,
        n_jobs=-1
    )
    
    best_threshold = 0.5
    best_recall = 0
    
    print("\nThresh | Acc    | Prec   | Recall | F1     | Tamper Rec")
    print("-" * 55)
    
    for threshold in [0.3, 0.35, 0.4, 0.45, 0.5]:
        acc, prec, rec, f1, cm = evaluate_with_threshold(
            model, X_clean, y, use_oversample=True, threshold=threshold
        )
        
        tamper_rec = cm[1,1] / (cm[1,0] + cm[1,1]) if (cm[1,0] + cm[1,1]) > 0 else 0
        
        print(f" {threshold:.2f}  | {acc:.4f} | {prec:.4f} | {rec:.4f} | {f1:.4f} | {tamper_rec:.4f}")
        
        if tamper_rec > best_recall:
            best_recall = tamper_rec
            best_threshold = threshold
    
    print("\n" + "=" * 60)
    print(f"BEST threshold: {best_threshold}")
    print(f"Tampered recall achieved: {best_recall:.4f}")
    print("=" * 60)


if __name__ == "__main__":
    main()