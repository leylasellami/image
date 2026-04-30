import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import classification_report, accuracy_score
from sklearn.utils import shuffle

from backend.engine.ml.training.dataset_loader import load_dataset
from backend.engine.ml.features.feature_extractor import extract_features

print("Loading dataset...")

dataset = load_dataset(
    "backend/engine/ml/dataset/CASIA2.0_revised"
)

# -------------------------
# 1. Shuffle dataset (IMPORTANT)
# -------------------------
dataset = shuffle(dataset, random_state=42)

print("Total samples:", len(dataset))

# -------------------------
# 2. Limit only for stable testing (you can increase later)
# -------------------------
dataset = dataset[:2000]

X = []
y = []

print("Extracting features...")

for image_path, label in dataset:
    try:
        features = extract_features(image_path)
        X.append(features)
        y.append(label)
    except:
        continue

X = np.array(X)
y = np.array(y)

print("Final feature shape:", X.shape)

# -------------------------
# 3. Cross Validation (REAL TEST)
# -------------------------
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

accuracies = []

fold = 1

for train_index, test_index in skf.split(X, y):

    print(f"\n--- Fold {fold} ---")

    X_train, X_test = X[train_index], X[test_index]
    y_train, y_test = y[train_index], y[test_index]

    model = RandomForestClassifier(
        n_estimators=150,
        max_depth=20,
        random_state=42,
        class_weight="balanced"
    )

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    accuracies.append(acc)

    print("Accuracy:", acc)
    print(classification_report(y_test, y_pred))

    fold += 1

# -------------------------
# 4. Final Result
# -------------------------
print("\n======================")
print("FINAL RESULTS")
print("======================")

print("Mean Accuracy:", np.mean(accuracies))
print("Std Dev:", np.std(accuracies))