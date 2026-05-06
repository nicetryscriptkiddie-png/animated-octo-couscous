import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(page_title="UPI Fraud Detector", layout="centered")

st.title("💳 UPI Fraud Detection System")

# ==============================
# LOAD MODEL
# ==============================
@st.cache_resource
def load_model():
    return joblib.load("fraud_pipeline_2024.pkl")

pipeline = load_model()

# ==============================
# INPUT UI
# ==============================
st.header("Enter Transaction Details")

transaction_type = st.selectbox("Transaction Type", ["P2P", "P2M"])

merchant_category = st.selectbox(
    "Merchant Category",
    ["Grocery", "Fuel", "Shopping", "Food", "Utilities", "Transport", "Other", "Entertain"]
)

sender_state = st.selectbox(
    "Sender State",
    ["Delhi", "Uttar Prad", "Karnataka", "Telangana", "Maharashtra", "Gujarat"]
)

sender_bank = st.selectbox(
    "Sender Bank",
    ["SBI", "Axis", "ICICI", "HDFC", "Yes Bank", "IndusInd", "Kotak"]
)

receiver_bank = st.selectbox(
    "Receiver Bank",
    ["SBI", "Axis", "ICICI", "HDFC", "Yes Bank", "IndusInd", "Kotak"]
)

device_type = st.selectbox("Device Type", ["Android", "iOS"])

network_type = st.selectbox("Network Type", ["3G", "4G", "5G", "WiFi"])

hour_of_day = st.slider("Hour of Day", 0, 23)

day_of_week = st.selectbox(
    "Day of Week",
    ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
)

is_weekend = 1 if day_of_week in ["Saturday", "Sunday"] else 0

amount = st.number_input("Transaction Amount (INR)", min_value=1.0)

# ==============================
# PREDICTION
# ==============================
if st.button("Check Fraud"):

    log_amount = np.log1p(amount)

    input_data = pd.DataFrame([{
        "transaction type": transaction_type,
        "merchant_category": merchant_category,
        "sender_state": sender_state,
        "sender_bank": sender_bank,
        "receiver_bank": receiver_bank,
        "device_type": device_type,
        "network_type": network_type,
        "hour_of_day": hour_of_day,
        "day_of_week": day_of_week,
        "is_weekend": is_weekend,
        "log_amount": log_amount
    }])

    prediction = pipeline.predict(input_data)[0]
    probability = pipeline.predict_proba(input_data)[0][1]

    st.subheader("Result")

    if prediction == 1:
        st.error(f"⚠️ Fraud Detected! ")
    else:
        st.success(f"✅ Legitimate Transaction ")