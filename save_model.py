
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# Load dataset
df = pd.read_csv("processed/final_dataset.csv")

X = df.drop(columns=["Label"])
y = df["Label"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Train model
model = RandomForestClassifier(
    n_estimators=50,
    random_state=42,
    n_jobs=1
)

model.fit(X_train, y_train)

# Save trained model
joblib.dump(model, "cyberattack_model.pkl")

print("Model saved successfully!")
print("File: cyberattack_model.pkl")
