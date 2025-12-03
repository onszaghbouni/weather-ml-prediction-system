import streamlit as st
import numpy as np
import pandas as pd
import joblib

# =============================
# LOAD MODEL & SCALER
# =============================
model = joblib.load("weather_model.pkl")
scaler = joblib.load("weather_scaler.pkl")

st.set_page_config(
    page_title="🌤️ Weather Temperature Prediction",
    page_icon="🌡️",
    layout="centered"
)

# =============================
# UI TITLE
# =============================
st.title("🌤️ AI Weather Prediction")
st.write("Predict daily **mean temperature** using a trained Machine Learning model.")

# =============================
# USER INPUT FIELDS (based on final 8 numeric features)
# =============================

st.subheader("📌 Enter Weather Data")

precip = st.slider("Precip", 0.0, 50.0, 1.0)
wind = st.slider("WindGustSpd", 0.0, 150.0, 10.0)
maxt = st.slider("MaxTemp", -20.0, 50.0, 20.0)
mint = st.slider("MinTemp", -40.0, 40.0, 10.0)
snow = st.slider("Snowfall", 0.0, 100.0, 0.0)
speed = st.slider("SPD (Wind Speed)", 0.0, 100.0, 5.0)
rhx = st.slider("RHX (Max humidity)", 0.0, 100.0, 75.0)
rhn = st.slider("RHN (Min humidity)", 0.0, 100.0, 50.0)

# =============================
# PREDICTION
# =============================
if st.button("Predict Temperature"):

    features = np.array([
        precip, wind, maxt, mint, snow, speed, rhx, rhn
    ]).reshape(1, -1)

    scaled = scaler.transform(features)
    prediction = model.predict(scaled)[0]

    st.subheader("🌡️ Prediction:")
    st.success(f"Estimated Mean Temperature: **{prediction:.2f} °C**")

    if prediction < 0:
        st.warning("It's freezing! Bundle up ❄️")
    elif prediction < 10:
        st.info("Cold day 🧊")
    elif prediction < 25:
        st.info("Mild weather 🌥️")
    else:
        st.success("Hot day ☀️")

st.markdown("---")
st.write("Model trained using Linear Regression with R² > 0.99")
