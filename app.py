import os
from datetime import datetime

import streamlit as st
import pandas as pd
import joblib

from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)
from sklearn.model_selection import train_test_split

st.set_page_config(
    page_title="AI Cyberattack Detection",
    page_icon="🛡️",
    layout="wide"
)

# Custom Dashboard Styling
st.markdown("""
<style>
.stApp {
    background-color: #0E1117;
    color: #FFFFFF;
}

h1, h2, h3 {
    color: #00BFFF;
}

[data-testid="stMetric"] {
    background-color: #1E293B;
    border: 1px solid #334155;
    padding: 15px;
    border-radius: 12px;
}

[data-testid="stMetricValue"] {
    color: #00D4FF;
}

.stButton button {
    background-color: #0077B6;
    color: white;
    border-radius: 8px;
}
</style>
""", unsafe_allow_html=True)

# Load model
model = joblib.load("cyberattack_model.pkl")

st.title("🛡️ AI-Based Cyberattack Detection System")
# Sidebar
st.sidebar.title("🛡️ CyberGuard AI")

st.sidebar.write("AI-Based Cyberattack Detection")

st.sidebar.divider()

st.sidebar.subheader("Project Details")

st.sidebar.write("**Model:** Random Forest")
st.sidebar.write("**Dataset:** CICIDS2017")
st.sidebar.write("**Task:** Binary Classification")

st.sidebar.divider()

st.sidebar.subheader("Detection Classes")

st.sidebar.write("🟢 BENIGN - Normal Traffic")
st.sidebar.write("🔴 ATTACK - Malicious Traffic")

st.sidebar.divider()

st.sidebar.caption("AI & Data Science Project")
st.write("Machine Learning based network intrusion detection.")
# Project Overview
st.info("""
This system uses Machine Learning to analyze network traffic
and identify potentially malicious activities.

Upload a network traffic CSV file to detect BENIGN and ATTACK records.
""")

st.success("Random Forest Model Loaded Successfully!")

st.divider()

# CSV Upload Section
st.header("📂 Batch Cyberattack Detection")

uploaded_file = st.file_uploader(
    "Upload Network Traffic CSV",
    type=["csv"]
)

if uploaded_file is not None:

    try:
        data = pd.read_csv(uploaded_file)

        # Check required columns
        required_features = list(model.feature_names_in_)

        missing = [
            col for col in required_features
            if col not in data.columns
        ]

        if missing:
            st.error(f"Missing columns: {missing}")

        else:
            # Select features in correct order
            X = data[required_features]

            # Convert features to numeric
            X = X.apply(pd.to_numeric, errors="coerce")

            # Handle infinite values
            X = X.replace(
                [float("inf"), float("-inf")],
                float("nan")
            )

            if X.isnull().any().any():
                st.error("CSV contains missing or invalid values.")

            else:
                if st.button("Detect Cyberattacks", type="primary"):

                    # Make predictions
                    predictions = model.predict(X)
                    probabilities = model.predict_proba(X)

                    # Prepare results
                    results = data.copy()

                    results["Prediction"] = predictions

                    results["Confidence"] = (
                        probabilities.max(axis=1) * 100
                    ).round(2)

                    # Count predictions
                    attack_count = int(
                        (predictions == "ATTACK").sum()
                    )

                    benign_count = int(
                        (predictions == "BENIGN").sum()
                    )

                    total = len(results)

                    # Save detection history
                    history_file = "processed/detection_history.csv"

                    os.makedirs("processed", exist_ok=True)

                    history_record = pd.DataFrame([{
                        "Date & Time": datetime.now().strftime(
                            "%d-%m-%Y %H:%M:%S"
                        ),
                        "File Name": uploaded_file.name,
                        "Total Records": total,
                        "Attacks Detected": attack_count,
                        "Benign Records": benign_count
                    }])

                    history_record.to_csv(
                        history_file,
                        mode="a",
                        header=not os.path.exists(history_file),
                        index=False
                    )

                    st.success("Detection history saved!")

                    # Detection Results
                    st.subheader("Detection Results")

                    col1, col2, col3 = st.columns(3)

                    with col1:
                        st.metric("📁 Total Records", total)

                    with col2:
                        st.metric("🚨 Attacks Detected", attack_count)

                    with col3:
                        st.metric("🟢 Benign Records", benign_count) 
                        
                    if attack_count > 0:
                        st.error(
                            f"⚠️ {attack_count} potentially "
                            "malicious records detected!"
                        )
                    else:
                        st.success(
                            "No attacks detected in this upload."
                        )

                    # Attack Distribution Chart
                    st.subheader("📊 Attack Distribution")

                    chart_data = pd.DataFrame({
                        "Category": ["ATTACK", "BENIGN"],
                        "Records": [attack_count, benign_count]
                    })

                    st.bar_chart(
                        chart_data.set_index("Category")
                    )

                    # Prediction Table
                    st.subheader("Prediction Table")

                    st.dataframe(
                        results,
                        use_container_width=True
                    )

                    # Download Results
                    csv = results.to_csv(
                        index=False
                    ).encode("utf-8")

                    st.download_button(
                        label="📥 Download Detection Results",
                        data=csv,
                        file_name="cyberattack_detection_results.csv",
                        mime="text/csv",
                        use_container_width=True
                    )

    except Exception as e:
        st.error(f"Error processing CSV: {e}")


# Detection History Section
st.divider()
st.header("📜 Detection History")

history_file = "processed/detection_history.csv"

if os.path.exists(history_file):

    history = pd.read_csv(history_file)

    st.dataframe(
        history,
        use_container_width=True
    )

else:
    st.info("No detection history available yet. Upload a CSV and run detection.")

# Confusion Matrix Section goes here

# Confusion Matrix Section
st.divider()
st.header("📈 Model Evaluation")

# Load dataset
evaluation_data = pd.read_csv("processed/final_dataset.csv")

X_eval = evaluation_data.drop("Label", axis=1)
y_eval = evaluation_data["Label"]

# Use the same test split
_, X_test, _, y_test = train_test_split(
    X_eval,
    y_eval,
    test_size=0.2,
    random_state=42,
    stratify=y_eval
)

# Predict test data
y_pred = model.predict(X_test)

# Calculate confusion matrix
cm = confusion_matrix(
    y_test,
    y_pred,
    labels=["ATTACK", "BENIGN"]
)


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

# Display evaluation metrics
st.subheader("📊 Performance Metrics")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Accuracy", f"{accuracy * 100:.2f}%")
col2.metric("Precision", f"{precision * 100:.2f}%")
col3.metric("Recall", f"{recall * 100:.2f}%")
col4.metric("F1 Score", f"{f1 * 100:.2f}%")


# Display confusion matrix
st.subheader("Confusion Matrix")

confusion_df = pd.DataFrame(
    cm,
    index=["Actual Attack", "Actual Benign"],
    columns=["Predicted Attack", "Predicted Benign"]
)

st.dataframe(confusion_df, use_container_width=True)

st.caption(
    "The confusion matrix shows correctly and incorrectly classified records."
)

st.divider()

st.caption(
    "AI-Based Cyberattack Detection System | Random Forest"
)
