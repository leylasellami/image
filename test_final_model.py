"""
Final improved training with class balancing strategies.
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    classification_report, accuracy_score, precision_score, 
    recall_score, f1_score, confusion_matrix
)
from sklearn.utils import shuffle, resample

from backend.engine.ml.training.dataset_loader import load_dataset
from backend.engine.ml.features.feature_extractor import extract_features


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
        except:
            failed += 1
    
    X = np.array(X)
    y = np.array(y)
    
    return X, y


def clean_features(X, variance_threshold=0.001, correlation_threshold=0.85):
    """Clean features."""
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


def balance_classes(X, y, strategy='oversample'):
    """Balance classes using oversampling or undersampling."""
    X_class0 = X[y == 0]
    X_class1 = X[y == 1]
    y_class0 = y[y == 0]
    y_class1 = y[y == 1]
    
    if strategy == 'oversample':
        X_class1_up = resample(X_class1, replace=True, n_samples=len(X_class0), random_state=42)
        y_class1_up = np.ones(len(X_class0))
        X_balanced = np.vstack([X_class0, X_class1_up])
        y_balanced = np.concatenate([y_class0, y_class1_up])
    else:
        min_size = min(len(X_class0), len(X_class1))
        X_class0_down = resample(X_class0, n_samples=min_size, random_state=42)
        X_class1_down = resample(X_class1, n_samples=min_size, random_state=42)
        X_balanced = np.vstack([X_class0_down, X_class1_down])
        y_balanced = np.concatenate([np.zeros(min_size), np.ones(min_size)])
    
    return X_balanced, y_balanced


def evaluate_balanced(model, X, y, use_oversample=True):
    """Evaluate with class balancing."""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    accuracies, precisions, recalls, f1s = [], [], [], []
    conf_matrices = []
    
    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), 1):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        if use_oversample:
            X_train_bal, y_train_bal = balance_classes(X_train, y_train, 'oversample')
        else:
            X_train_bal, y_train_bal = X_train, y_train
        
        scaler = StandardScaler()
        X_train_bal = scaler.fit_transform(X_train_bal)
        X_test = scaler.transform(X_test)
        
        model.fit(X_train_bal, y_train_bal)
        y_pred = model.predict(X_test)
        
        accuracies.append(accuracy_score(y_test, y_pred))
        precisions.append(precision_score(y_test, y_pred, average='weighted', zero_division=0))
        recalls.append(recall_score(y_test, y_pred, average='weighted', zero_division=0))
        f1s.append(f1_score(y_test, y_pred, average='weighted', zero_division=0))
        conf_matrices.append(confusion_matrix(y_test, y_pred))
    
    avg_cm = np.mean(conf_matrices, axis=0)
    tamper_recall = avg_cm[1,1] / (avg_cm[1,0] + avg_cm[1,1]) if (avg_cm[1,0] + avg_cm[1,1]) > 0 else 0
    
    print(f"Accuracy:  {np.mean(accuracies):.4f} (+/- {np.std(accuracies):.4f})")
    print(f"Precision: {np.mean(precisions):.4f}")
    print(f"Recall:   {np.mean(recalls):.4f}")
    print(f"F1-Score: {np.mean(f1s):.4f}")
    print(f"Tampered Recall: {tamper_recall:.4f}")
    print(f"Confusion Matrix:\n{avg_cm}")
    
    return np.mean(accuracies), tamper_recall


def main():
    print("=" * 60)
    print("FINAL MODEL WITH CLASS BALANCING")
    print("=" * 60)
    
    print("\n[1] Loading...")
    X, y = load_and_extract_features("backend/engine/ml/dataset/CASIA2.0_revised", 2000)
    print(f"Features: {X.shape[1]}, Samples: {len(X)}")
    print(f"Class 0: {np.sum(y==0)}, Class 1: {np.sum(y==1)}")
    
    print("\n[2] Cleaning...")
    X_clean = clean_features(X)
    print(f"After cleaning: {X_clean.shape[1]}")
    
    print("\n[3] Testing different configurations...")
    
    configs = [
        ("RF + Oversample + class_weight", 
         RandomForestClassifier(n_estimators=300, max_depth=25, min_samples_split=3,
                           class_weight='balanced', random_state=42, n_jobs=-1), True),
        ("RF + Oversample + sample_weight", 
         RandomForestClassifier(n_estimators=300, max_depth=20, min_samples_split=3,
                           class_weight='balanced', random_state=42, n_jobs=-1), True),
        ("GB + Oversample", 
         GradientBoostingClassifier(n_estimators=200, max_depth=8, learning_rate=0.1,
                                   random_state=42), True),
    ]
    
    best_acc = 0
    best_recall = 0
    best_config = None
    
    for name, model, use_bal in configs:
        print(f"\n--- {name} ---")
        acc, recall = evaluate_balanced(model, X_clean, y, use_bal)
        
        if recall > best_recall:
            best_recall = recall
            best_acc = acc
            best_config = name
    
    print("\n" + "=" * 60)
    print(f"BEST: {best_config}")
    print(f"Accuracy: {best_acc:.4f}, Tampered Recall: {best_recall:.4f}")
    print("=" * 60)


if __name__ == "__main__":
    main()