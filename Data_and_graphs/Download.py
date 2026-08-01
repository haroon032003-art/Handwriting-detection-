import kagglehub
import os

print("Downloading EMNIST dataset from Kaggle...")
path = kagglehub.dataset_download("crawford/emnist")

print("Path to dataset files:", path)
print("Files:", os.listdir(path))
print("\nNote: Copy this path into Train_augmented.py's 'base_path' variable")