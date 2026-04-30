from backend.engine.ml.features.feature_extractor import extract_features

image_path = "backend/engine/ml/dataset/CASIA2.0_revised/Au/Au_ani_00001.jpg"

features = extract_features(image_path)

print("Feature vector length:", len(features))

print("\nFirst 10 features:")
print(features[:10])