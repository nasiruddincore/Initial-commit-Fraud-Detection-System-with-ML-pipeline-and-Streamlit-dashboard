import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt

st.set_page_config(page_title="Fraud Detection Dashboard", layout="wide")

# -------------------------------
# LOAD MODEL & SCALER
# -------------------------------
base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

model_path = os.path.join(base, "models", "model.pkl")
scaler_path = os.path.join(base, "models", "scaler.pkl")

if not os.path.exists(model_path) or not os.path.exists(scaler_path):
    st.error("Model or Scaler not found. Run main.py first.")
    st.stop()

model = joblib.load(model_path)
scaler = joblib.load(scaler_path)

st.title("💳 Credit Card Fraud Detection Dashboard")

# -------------------------------
# THRESHOLD
# -------------------------------
threshold = st.slider("Fraud Detection Threshold", 0.0, 1.0, 0.5)

# -------------------------------
# DATA PREP FUNCTION
# -------------------------------
def prepare_data(df):
    if "Class" in df.columns:
        df = df.drop("Class", axis=1)

    df = df.select_dtypes(include=[np.number]).fillna(0)

    expected = scaler.mean_.shape[0]

    if df.shape[1] != expected:
        df = df.iloc[:, :expected]

    return scaler.transform(df), df


# -------------------------------
# SAMPLE DATA GENERATOR
# -------------------------------
def generate_sample():
    df = pd.DataFrame({
        "Time": np.random.rand(20)*100000,
        "Amount": np.concatenate([
            np.random.rand(18)*200,     # normal
            np.random.rand(2)*2000      # suspicious
        ]),
        "V1": np.random.randn(20),
        "V2": np.random.randn(20),
        "V3": np.random.randn(20),
        "V4": np.random.randn(20),
    })
    return df


# -------------------------------
# PROCESS FUNCTION
# -------------------------------
def process(df):
    X, clean_df = prepare_data(df)

    probs = model.predict_proba(X)[:, 1]
    preds = (probs > threshold).astype(int)

    clean_df["Fraud_Probability"] = probs
    clean_df["Fraud_Prediction"] = preds

    return clean_df


# -------------------------------
# STYLE FUNCTION (HIGHLIGHT FRAUD)
# -------------------------------
def highlight_fraud(row):
    if row["Fraud_Prediction"] == 1:
        return ["background-color: #ffcccc"] * len(row)
    return [""] * len(row)


# -------------------------------
# OPTION 1: SAMPLE DATA
# -------------------------------
if st.button("Generate Sample Data"):
    df = generate_sample()

    st.subheader("Sample Data")
    st.dataframe(df)

    result = process(df)

    st.subheader("Prediction Results")
    st.dataframe(result.style.apply(highlight_fraud, axis=1))

    st.metric("Fraud Transactions", int(result["Fraud_Prediction"].sum()))

    st.subheader("Top Risky Transactions")
    st.dataframe(result.sort_values(by="Fraud_Probability", ascending=False).head(5))


# -------------------------------
# OPTION 2: FILE UPLOAD
# -------------------------------
file = st.file_uploader("Upload CSV File", type=["csv"])

if file:
    df = pd.read_csv(file)

    st.subheader("Uploaded Data")
    st.dataframe(df.head())

    result = process(df)

    st.subheader("Prediction Results")
    st.dataframe(result.style.apply(highlight_fraud, axis=1))

    # -------------------------------
    # METRICS
    # -------------------------------
    fraud_count = int(result["Fraud_Prediction"].sum())
    total = len(result)

    col1, col2 = st.columns(2)
    col1.metric("Total Transactions", total)
    col2.metric("Frauds Detected", fraud_count)

    # -------------------------------
    # CHART
    # -------------------------------
    st.subheader("Fraud Distribution")
    fig, ax = plt.subplots()
    result["Fraud_Prediction"].value_counts().plot(kind="bar", ax=ax)
    ax.set_title("Fraud vs Normal")
    st.pyplot(fig)

    # -------------------------------
    # TOP RISKY
    # -------------------------------
    st.subheader("Top Risky Transactions")
    st.dataframe(result.sort_values(by="Fraud_Probability", ascending=False).head(5))

    # -------------------------------
    # ALERT
    # -------------------------------
    if fraud_count > 0:
        st.error("🚨 Fraudulent Transactions Detected!")
    else:
        st.success("✅ No Fraud Detected")

    # -------------------------------
    # DOWNLOAD
    # -------------------------------
    csv = result.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download Results",
        csv,
        "fraud_predictions.csv",
        "text/csv"
    )