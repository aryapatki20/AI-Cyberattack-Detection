🛡️ AI-Based Cyberattack Detection System
An AI-powered network intrusion detection system that uses Machine Learning to classify network traffic as BENIGN or ATTACK using the CICIDS2017 dataset.

📌 Project Overview
This project uses a Random Forest classification model to identify potentially malicious network traffic. Users can upload a CSV file containing network traffic features and receive predictions through an interactive Streamlit dashboard.

✨ Features
Machine Learning-based cyberattack detection.
Random Forest classification algorithm.
BENIGN and ATTACK traffic classification.
CSV file upload for predictions.
Prediction confidence scores.
Attack and benign traffic statistics.
Interactive dashboard and visualizations.
Detection history tracking.
Model evaluation with a confusion matrix.
Downloadable prediction results.
🧰 Technologies Used
Python
Pandas and NumPy
Scikit-learn
Streamlit
Plotly
Joblib
📊 Dataset
CICIDS2017 – Canadian Institute for Cybersecurity

The dataset contains network traffic records used for training and evaluating the machine learning model.

Dataset source: https://www.unb.ca/cic/datasets/ids-2017.html

🤖 Machine Learning Model
Algorithm: Random Forest Classifier
Number of estimators: 50
Classification type: Binary Classification
Classes: BENIGN and ATTACK
📈 Model Performance
Evaluation results on the sampled dataset using a stratified random train-test split:

Metric	Score
Accuracy	99.08%
Precision (ATTACK)	99.34%
Recall (ATTACK)	98.52%
F1-Score (ATTACK)	98.93%
Note: These results are from the project's sampled dataset and random train-test split. They do not establish performance on unseen real-world network traffic.

⚙️ Installation and Setup
Clone the repository:

git clone https://github.com/aryapatki20/AI-Cyberattack-Detection.git
Navigate to the project folder:

cd AI-Cyberattack-Detection
Install the required libraries:

pip install -r requirements.txt
Run the Streamlit application:

streamlit run app.py
📁 Project Structure
AI-Cyberattack-Detection/
│
├── app.py
├── cyberattack_model.pkl
├── preprocess.py
├── clean_data.py
├── feature_selection.py
├── train_model.py
├── save_model.py
├── evaluate_model.py
├── scale_data.py
├── check_dataset.py
├── inspect_labels.py
├── make_test_sample.py
├── .gitignore
├── requirements.txt
│
├── dataset/
└── processed/
⚠️ Limitations
The system currently uses uploaded CSV files rather than live network traffic.
Detection is limited to BENIGN and ATTACK classification.
Model performance needs further validation on independent, unseen network data.
🚀 Future Improvements
Real-time network traffic monitoring.
Multi-class cyberattack classification.
Integration with live network monitoring tools.
Improved model validation and optimization.

## 🖥️ Project Screenshots

### Main Dashboard
![Dashboard](screenshots/Screenshot%202026-12-13%20170911.png)

### Detection Results
![Detection Results](screenshots/Screenshot%202026-12-13%20170934.png)

### Model Evaluation
![Model Evaluation](screenshots/Screenshot%202026-12-13%20170951.png)

👩‍💻 Author
Arya Patki

B.Tech – Artificial Intelligence and Data Science

GitHub: https://github.com/aryapatki20

LinkedIn: https://www.linkedin.com/in/arya-patki20/