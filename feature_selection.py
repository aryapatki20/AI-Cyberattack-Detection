
import pandas as pd

# Load cleaned dataset
df = pd.read_csv("processed/cleaned_dataset.csv")

print("Original shape:", df.shape)

# Remove duplicate label column
if "Label.1" in df.columns:
    df.drop(columns=["Label.1"], inplace=True)

# Separate input features and target
X = df.drop(columns=["Label"])
y = df["Label"]

# Keep numerical features only
X = X.select_dtypes(include=["number"])

# Remove duplicate columns (same values)
X = X.loc[:, ~X.T.duplicated()]

# Combine features and target
final_df = X.copy()
final_df["Label"] = y

# Save selected dataset
final_df.to_csv("processed/final_dataset.csv", index=False)

print("\nSelected dataset shape:", final_df.shape)
print("Number of features:", X.shape[1])
print("\nClass distribution:")
print(y.value_counts())

print("\nSaved as processed/final_dataset.csv")
