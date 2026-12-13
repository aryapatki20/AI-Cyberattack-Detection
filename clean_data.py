
import pandas as pd
import numpy as np

# Load processed dataset
df = pd.read_csv("processed/binary_dataset.csv")

print("Before cleaning:", df.shape)

# Remove extra spaces from column names
df.columns = df.columns.str.strip()

# Replace infinite values with missing values
df.replace([np.inf, -np.inf], np.nan, inplace=True)

# Fill missing numeric values with column median
numeric_columns = df.select_dtypes(include=np.number).columns

for column in numeric_columns:
    df[column] = df[column].fillna(df[column].median())

# Remove rows with any remaining missing values
df.dropna(inplace=True)

# Save cleaned dataset
df.to_csv("processed/cleaned_dataset.csv", index=False)

print("\nAfter cleaning:", df.shape)
print("Remaining missing values:", df.isnull().sum().sum())
print("\nDataset saved successfully!")
