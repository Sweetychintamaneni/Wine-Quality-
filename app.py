import streamlit as st
import numpy as np
import pickle

# =========================
# Page Config
# =========================
st.set_page_config(
    page_title="Wine Quality Prediction",
    page_icon="🍷",
    layout="centered"
)

# =========================
# Load Model & Scaler
# =========================
with open("finalized_RFmodel.sav", "rb") as f:
    model = pickle.load(f)

with open("scaler_model.sav", "rb") as f:
    scaler = pickle.load(f)

# =========================
# Title
# =========================
st.markdown(
    "<h1 style='text-align: center;'>Edunet Foundation🍷 Wine Quality Prediction</h1>",
    unsafe_allow_html=True
)
st.markdown(
    "<p style='text-align: center;'>Enter realistic wine chemical values. Suggested ranges are shown for guidance.</p>",
    unsafe_allow_html=True
)

st.divider()

# =========================
# Input Fields
# =========================
st.subheader("Wine Chemical Properties")

col1, col2 = st.columns(2)

with col1:
    fixed_acidity = st.number_input("Fixed Acidity", 0.0, 20.0, 7.4)
    citric_acid = st.number_input("Citric Acid", 0.0, 1.0, 0.00)
    chlorides = st.number_input("Chlorides", 0.0, 1.0, 0.08)
    total_sulfur_dioxide = st.number_input("Total Sulfur Dioxide", 0.0, 300.0, 34.0)
    pH = st.number_input("pH", 2.0, 5.0, 3.51)
    alcohol = st.number_input("Alcohol (%)", 0.0, 20.0, 9.40)

with col2:
    volatile_acidity = st.number_input("Volatile Acidity", 0.0, 2.0, 0.70)
    residual_sugar = st.number_input("Residual Sugar", 0.0, 20.0, 1.90)
    free_sulfur_dioxide = st.number_input("Free Sulfur Dioxide", 0.0, 100.0, 11.0)
    density = st.number_input("Density", 0.9900, 1.0100, 0.9978, format="%.4f")
    sulphates = st.number_input("Sulphates", 0.0, 2.0, 0.56)

st.divider()

# =========================
# Prediction Button
# =========================
if st.button("Predict Wine Quality"):
    # Feature order MUST match training
    input_data = np.array([[
        fixed_acidity,
        volatile_acidity,
        citric_acid,
        residual_sugar,
        chlorides,
        free_sulfur_dioxide,
        total_sulfur_dioxide,
        density,
        pH,
        sulphates,
        alcohol
    ]])

    # Scale input
    scaled_data = scaler.transform(input_data)

    # Predict
    prediction = model.predict(scaled_data)[0]

    # =========================
    # Display Output
    # =========================
    st.success(f"Predicted Wine Quality Score: {int(prediction)}")

    # Quality Interpretation
    if prediction <= 4:
        quality_text = "Poor"
    elif prediction == 5:
        quality_text = "Average"
    elif prediction == 6:
        quality_text = "Good"
    else:
        quality_text = "Excellent"

    st.info(f"Quality Interpretation: {quality_text}")