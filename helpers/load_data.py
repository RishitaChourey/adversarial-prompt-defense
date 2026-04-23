import os,shutil
import pandas as pd
import kagglehub

# Download dataset
path = kagglehub.dataset_download("sssonnn/banking77")
print("Dataset path:", path)

# Your project's local data folder
project_data_dir = "../data"
os.makedirs(project_data_dir, exist_ok=True)

# Copy all dataset files into data/
for file in os.listdir(path):
    source = os.path.join(path, file)
    destination = os.path.join(project_data_dir, file)

    if os.path.isfile(source):
        shutil.copy2(source, destination)

print(f"Dataset saved in {project_data_dir}")
# Load train split
train_path = os.path.join(path, "train.csv")
df = pd.read_csv(train_path)

# Unique numeric labels
print("Unique label IDs:")
print(sorted(df["label"].unique()))

# Unique class names
classes = sorted(df["label_text"].unique())

print(f"\nTotal classes: {len(classes)}")
print("\nClass labels:")
for c in classes:
    print(c)