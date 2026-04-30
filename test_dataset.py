from backend.engine.ml.training.dataset_loader import load_dataset

dataset = load_dataset(
    'backend/engine/ml/dataset/CASIA2.0_revised'
)

print("Total samples:", len(dataset))

# حساب الفئات

authentic = sum(1 for d in dataset if d[1] == 0)
tampered = sum(1 for d in dataset if d[1] == 1)

print("Authentic:", authentic)
print("Tampered:", tampered)