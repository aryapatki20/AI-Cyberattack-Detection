
import pandas as pd
from sklearn.model_selection import train_test_split

# Load the selected dataset
df = pd.read_csv("processed/final_dataset.csv")

# Separate features and labels
X = df.drop(columns=["Label"])
y = df["Label"]

# Recreate the same train-test split used for training
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Save 200 test records without their actual labels
test_sample = X_test.head(200)

test_sample.to_csv(
    "processed/test_sample.csv",
    index=False
)

print("Test sample created successfully!")
print("Records:", len(test_sample))
print("Features:", len(test_sample.columns))
print("Saved: processed/test_sample.csv")
