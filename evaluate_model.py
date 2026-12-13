
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# Load dataset
data = pd.read_csv("processed/final_dataset.csv")

# Separate features and target
X = data.drop("Label", axis=1)
y = data["Label"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Load trained model
model = joblib.load("cyberattack_model.pkl")

# Make predictions
y_pred = model.predict(X_test)

# Calculate evaluation metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(
    y_test, y_pred, pos_label="ATTACK"
)
recall = recall_score(
    y_test, y_pred, pos_label="ATTACK"
)
f1 = f1_score(
    y_test, y_pred, pos_label="ATTACK"
)

# Display results
print("\n===== MODEL EVALUATION =====")

print("Accuracy:", round(accuracy * 100, 2), "%")
print("Precision:", round(precision * 100, 2), "%")
print("Recall:", round(recall * 100, 2), "%")
print("F1 Score:", round(f1 * 100, 2), "%")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred, labels=["ATTACK", "BENIGN"]))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nModel evaluation completed!")
