# 💳 Credit Card Fraud Detection System

## 📌 Overview
This project is an end-to-end Machine Learning system designed to detect fraudulent credit card transactions using imbalanced classification techniques. It includes data preprocessing, model training, and an interactive dashboard for real-time fraud analysis.

---

## 🚀 Problem Statement
Credit card fraud is rare but highly impactful. Traditional accuracy-based models fail due to class imbalance. This project focuses on detecting fraud using precision-recall optimized techniques.

---

## 🧠 Solution
- Built a classification model using **Random Forest**
- Handled class imbalance using **SMOTE**
- Designed a **Streamlit dashboard** for real-time prediction and analysis
- Implemented **threshold-based fraud detection**

---

## 🛠️ Tech Stack
- Python
- Pandas, NumPy
- Scikit-learn
- Imbalanced-learn (SMOTE)
- Matplotlib
- Streamlit
- SQLite (for storage)
- Joblib (model saving)

---

## ⚙️ Features
- Fraud detection using ML model
- Probability-based prediction
- Adjustable fraud threshold
- CSV upload for transaction analysis
- Sample data simulation
- Fraud highlighting in dashboard
- Top risky transactions view
- Download prediction results

---

## 📊 Model Details
- Algorithm: Random Forest Classifier
- Evaluation: Precision, Recall, F1-score
- Handles imbalanced data using SMOTE
- Focus on minimizing false negatives (fraud misses)

---

## 🖥️ Dashboard
The Streamlit dashboard provides:
- Real-time fraud prediction
- Fraud probability score
- Threshold tuning slider
- Visualizations (fraud vs normal)
- Alert system for detected frauds
