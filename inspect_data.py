
import pandas as pd

# Load dataset
df = pd.read_csv("data/used_cars.csv")

# 1. Dataset dimensions
print("\n===== DATASET SHAPE =====")
print(df.shape)

# 2. First five records
print("\n===== FIRST 5 RECORDS =====")
print(df.head())

# 3. Dataset information
print("\n===== DATASET INFORMATION =====")
df.info()

# 4. Missing values
print("\n===== MISSING VALUES =====")
print(df.isnull().sum())

# 5. Duplicate records
print("\n===== DUPLICATES =====")
print(df.duplicated().sum())

# 6. Statistical summary
print("\n===== STATISTICAL SUMMARY =====")
print(df.describe(include="all"))

# Remove duplicate records
df = df.drop_duplicates()

# Save cleaned dataset
df.to_csv("data/cleaned_cars.csv", index=False)

print("\nCleaned dataset saved successfully!")
print("Final shape:", df.shape)
