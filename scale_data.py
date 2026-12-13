
import pandas as pd
from sklearn.preprocessing import StandardScaler

# Load selected dataset
df = pd.read_csv("processed/final_dataset.csv")

# Separate features and target
X = df.drop(columns=["Label"])
y = df["Label"]

# Apply feature scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Convert scaled data back to DataFrame
scaled_df = pd.DataFrame(X_scaled, columns=X.columns)

# Add target column
scaled_df["Label"] = y.values

# Save scaled dataset
scaled_df.to_csv("processed/scaled_dataset.csv", index=False)

print("Scaling completed successfully!")
print("Dataset shape:", scaled_df.shape)
print("\nFirst 5 rows:")
print(scaled_df.head())

print("\nSaved as processed/scaled_dataset.csv")
