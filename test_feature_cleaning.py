import numpy as np
import pandas as pd

from sklearn.feature_selection import VarianceThreshold

from backend.engine.ml.training.dataset_loader import load_dataset
from backend.engine.ml.features.feature_extractor import extract_features

print("Loading dataset...")

dataset = load_dataset(
    'backend/engine/ml/dataset/CASIA2.0_revised'
)

print("Extracting sample features...")

sample_data = dataset[:300]

X = []

for image_path, label in sample_data:

    try:
        features = extract_features(image_path)
        X.append(features)

    except Exception as e:
        print("Error:", image_path)

X = np.array(X)

print("\nOriginal feature shape:", X.shape)

# إزالة features الثابتة

selector = VarianceThreshold(threshold=0.0001)

X_clean = selector.fit_transform(X)

print("After removing constant features:", X_clean.shape)

removed_features = X.shape[1] - X_clean.shape[1]

print("Removed constant features:", removed_features)