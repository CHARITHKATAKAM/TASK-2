import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("house_prices.csv")

print("First 5 rows:")
print(df.head())

# Missing values count
print("\nMissing Values Before Cleaning:")
print(df.isnull().sum())

# Visualize missing values
missing = df.isnull().sum()
missing = missing[missing > 0]

missing.plot(kind='bar', figsize=(10,5))
plt.title("Missing Values per Column")
plt.ylabel("Count")
plt.show()

# Numerical columns - Median Imputatio
num_cols = df.select_dtypes(include=[np.number]).columns
for col in num_cols:
    df[col].fillna(df[col].median(), inplace=True)

# Categorical columns - Mode Imputation
cat_cols = df.select_dtypes(include=['object']).columns
for col in cat_cols:
    df[col].fillna(df[col].mode()[0], inplace=True)

# Remove columns with >60% missing
threshold = 0.6
df = df.loc[:, df.isnull().mean() < threshold]

# Validation
print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

# Compare before & after
df_original = pd.read_csv("house_prices.csv")

print("\nDataset Shape Comparison:")
print("Before:", df_original.shape)
print("After:", df.shape)

# Save cleaned dataset
df.to_csv("cleaned_house_prices.csv", index=False)
print("\nCleaned dataset saved successfully!")
