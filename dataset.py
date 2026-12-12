
from datasets import load_dataset

# Dataset source
dataset_name = "multabench/extended-text-reg-used-car-pakistan"

print("Downloading Pakistani used car dataset...")

# Load dataset
dataset = load_dataset(dataset_name)

print("\nDataset downloaded successfully!")
print(dataset)

# Select the first available split
data = dataset[next(iter(dataset.keys()))]

# Convert to Pandas DataFrame
df = data.to_pandas()

# Save dataset as CSV
df.to_csv("data/used_cars.csv", index=False)

print("\nDataset saved successfully!")

# Display basic information
print("\nFirst 5 rows:")
print(df.head())

print("\nDataset shape:")
print(df.shape)

print("\nColumn names:")
print(df.columns.tolist())
