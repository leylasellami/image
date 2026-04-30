import numpy as np
import pandas as pd

from backend.engine.ml.training.dataset_loader import load_dataset
from backend.engine.ml.features.feature_extractor import extract_features

# تحميل dataset
dataset = load_dataset(
    'backend/engine/ml/dataset/CASIA2.0_revised'
)

print("Extracting features from sample dataset...")

# نأخذ عينة صغيرة فقط (200 صورة)
sample_data = dataset[:200]

X = []

for image_path, label in sample_data:

    try:
        features = extract_features(image_path)
        X.append(features)

    except Exception as e:
        print("Error processing:", image_path)

X = np.array(X)

print("Feature matrix shape:", X.shape)

# تحويل إلى DataFrame
df = pd.DataFrame(X)

# حساب correlation
corr_matrix = df.corr()

print("\nCorrelation Matrix (first 10 rows):")
print(corr_matrix.iloc[:10, :10])

# حساب أعلى correlation
high_corr = []

for i in range(len(corr_matrix.columns)):
    for j in range(i):
        if abs(corr_matrix.iloc[i, j]) > 0.8:
            high_corr.append(
                (i, j, corr_matrix.iloc[i, j])
            )

print("\nHighly Correlated Features (>0.8):")

if len(high_corr) == 0:
    print("No strong correlations found ✅")

else:
    for item in high_corr:
        print(item)

        