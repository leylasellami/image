import numpy as np

from backend.engine.ml.training.dataset_loader import load_dataset
from backend.engine.ml.features.feature_extractor import extract_features

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

print("Loading dataset...")

dataset = load_dataset(
    'backend/engine/ml/dataset/CASIA2.0_revised'
)

print("Extracting features (this may take time)...")

X = []
y = []

# نأخذ عينة صغيرة للتجربة الأولى
for image_path, label in dataset[:1000]:

    try:
        features = extract_features(image_path)
        X.append(features)
        y.append(label)

    except Exception as e:
        continue

X = np.array(X)
y = np.array(y)

print("Feature matrix shape:", X.shape)

# تقسيم البيانات
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# نموذج Random Forest
model = RandomForestClassifier(
    n_estimators=150,
    max_depth=20,
    random_state=42,
    class_weight="balanced"
)

print("Training model...")

model.fit(X_train, y_train)

print("Evaluating model...")

y_pred = model.predict(X_test)

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))