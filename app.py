import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

OUT_DIR = Path(__file__).parent / "dataset" / "outputS"

st.set_page_config(
    page_title="Credit Card Fraud Detection", page_icon="🏦", layout="wide")
model = joblib.load(f"{OUT_DIR}/model.joblib")
features = joblib.load(f"{OUT_DIR}/features.joblib")
st.title("💳 Credit Card Fraud Detection App ")

st.sidebar.title("Transaction Details")
st.sidebar.caption("Enter the transaction values and select Predict.")

with st.sidebar.expander("How to use this app", expanded=False):
    st.markdown(
        """
        **1. Enter the transaction details**  
        Add the transaction time and amount.

        **2. Adjust the fraud threshold**  
        A lower threshold is more cautious: it may flag more transactions.

        **3. Add PCA values if available**  
        Leave V1-V28 at `0.0` when these values are unknown.

        **4. Select Predict**  
        The result shows the estimated probability of fraud.
        """
    )

with st.expander("What do these results mean?"):
    st.markdown(
        """
        - **Normal:** The model found a lower estimated risk of fraud.
        - **Fraud:** The fraud probability met or passed the selected threshold.
        - **Fraud probability:** The model's estimate that the transaction is fraudulent.

        **Note:** This app provides an estimate, not proof. A real review may still be needed.
        """
    )

time_value = st.sidebar.number_input("Time", min_value=0.0, value=0.0, step=1.0)
amount = st.sidebar.number_input(
    "Amount", min_value=0.0, value=100.0, step=1.0, format="%.2f"
)
threshold = st.sidebar.slider(
    "Fraud probability threshold",
    min_value=0.05,
    max_value=0.95,
    value=0.50,
    step=0.05,
)

pca_values = {}
with st.sidebar.expander("PCA features (V1-V28)", expanded=False):
    for feature in features:
        if feature.startswith("V"):
            pca_values[feature] = st.number_input(
                feature,
                value=0.0,
                step=0.1,
                format="%.4f",
                key=f"input_{feature}",
            )

predict = st.sidebar.button("Predict", type="primary", use_container_width=True)

st.subheader("Transaction Prediction")
if predict:
    input_values = {"Time": time_value, "Amount": amount}
    input_values.update(pca_values)
    input_df = pd.DataFrame(
        [[input_values[feature] for feature in features]],
        columns=features,
    )

    probability = float(model.predict_proba(input_df)[0, 1])
    is_fraud = probability >= threshold

    if is_fraud:
        st.error("High fraud risk")
    else:
        st.success("Likely legitimate transaction")

    col1, col2 = st.columns(2)
    col1.metric("Fraud probability", f"{probability:.2%}")
    col2.metric("Decision", "Fraud" if is_fraud else "Normal")
else:
    st.info("Enter transaction details in the sidebar, then select **Predict**.")
