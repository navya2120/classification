import streamlit as st
import numpy as np
import pandas as pd
import pickle

# -------------------------------------------------
# Page Configuration
# -------------------------------------------------
st.set_page_config(
    page_title="Wine Quality Prediction",
    page_icon="🍷",
    layout="wide"
)

# -------------------------------------------------
# Custom CSS (SINGLE CLEAN BACKGROUND)
# -------------------------------------------------
st.markdown("""
<style>
.stApp {
    background-image: url("https://static.vecteezy.com/system/resources/previews/033/082/837/non_2x/ai-generated-fruits-grapes-wine-glasses-and-wine-bottles-on-a-classic-vintage-wooden-background-free-photo.jpeg");
    background-size: cover;
    background-position: center;
    background-repeat: no-repeat;
    background-attachment: fixed;
}

.main-box {
    background: rgba(0, 0, 0, 0.65);
    padding: 35px;
    border-radius: 25px;
}

.card {
    background: rgba(255, 255, 255, 0.18);
    backdrop-filter: blur(10px);
    padding: 25px;
    border-radius: 20px;
    margin-bottom: 20px;
    color: white;
}

.title {
    text-align: center;
    font-size: 44px;
    font-weight: bold;
    color: white;
}

.subtitle {
    text-align: center;
    font-size: 18px;
    color: #dddddd;
}

.result {
    font-size: 38px;
    font-weight: bold;
    text-align: center;
}
</style>
""", unsafe_allow_html=True)

# -------------------------------------------------
# MAIN CONTAINER
# -------------------------------------------------
st.markdown("<div class='main-box'>", unsafe_allow_html=True)

# -------------------------------------------------
# Title
# -------------------------------------------------
st.markdown("<div class='title'>🍷 Wine Quality Prediction</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>Machine Learning Based Wine Quality Analysis</div><br>", unsafe_allow_html=True)

# -------------------------------------------------
# Load Model & Scaler
# -------------------------------------------------
try:
    scaler = pickle.load(open("scaler_model.sav", "rb"))
    model = pickle.load(open("finalized_model.sav", "rb"))
except Exception as e:
    st.error("❌ Model or Scaler file load avvaledhu")
    st.write(e)
    st.stop()

# -------------------------------------------------
# Input Section
# -------------------------------------------------
st.markdown("<div class='card'><h3>🍇 Enter Wine Chemical Properties</h3></div>", unsafe_allow_html=True)

col1, col2, col3 = st.columns(3)

with col1:
    fixed_acidity = st.number_input("Fixed Acidity", 4.0, 16.0, 7.4)
    citric_acid = st.number_input("Citric Acid", 0.0, 1.0, 0.0)
    chlorides = st.number_input("Chlorides", 0.01, 0.5, 0.08)
    density = st.number_input("Density", 0.990, 1.005, 0.996)

with col2:
    volatile_acidity = st.number_input("Volatile Acidity", 0.1, 1.5, 0.7)
    residual_sugar = st.number_input("Residual Sugar", 0.1, 15.0, 2.0)
    free_sulfur_dioxide = st.number_input("Free Sulfur Dioxide", 1, 100, 15)
    pH = st.number_input("pH", 2.5, 4.5, 3.3)

with col3:
    total_sulfur_dioxide = st.number_input("Total Sulfur Dioxide", 6, 300, 46)
    sulphates = st.number_input("Sulphates", 0.3, 2.0, 0.6)
    alcohol = st.number_input("Alcohol", 8.0, 15.0, 10.0)

# -------------------------------------------------
# Prepare Input
# -------------------------------------------------
input_data = pd.DataFrame({
    'fixed acidity': [fixed_acidity],
    'volatile acidity': [volatile_acidity],
    'citric acid': [citric_acid],
    'residual sugar': [np.log1p(residual_sugar)],
    'chlorides': [np.log1p(chlorides)],
    'free sulfur dioxide': [free_sulfur_dioxide],
    'total sulfur dioxide': [np.log1p(total_sulfur_dioxide)],
    'density': [density],
    'pH': [pH],
    'sulphates': [np.log1p(sulphates)],
    'alcohol': [alcohol]
})

# -------------------------------------------------
# Prediction Button
# -------------------------------------------------
st.markdown("<br>", unsafe_allow_html=True)
center = st.columns([1, 2, 1])
with center[1]:
    predict = st.button("🔍 Predict Wine Quality", use_container_width=True)

# -------------------------------------------------
# Result Section
# -------------------------------------------------
if predict:
    scaled_data = scaler.transform(input_data)
    prediction = model.predict(scaled_data)
    quality = int(np.round(prediction[0]))

    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.markdown(f"<div class='result'>🍷 Quality Score: {quality}</div>", unsafe_allow_html=True)

    if quality <= 4:
        st.error("❌ Poor Quality Wine")
    elif quality <= 6:
        st.warning("⚠ Average Quality Wine")
    else:
        st.success("⭐ Excellent Quality Wine")

    st.markdown("</div>", unsafe_allow_html=True)

# -------------------------------------------------
# Footer
# -------------------------------------------------
st.markdown("<br><hr>", unsafe_allow_html=True)
st.markdown(
    "<center style='color:white;'>Wine Quality Prediction using Machine Learning & Streamlit</center>",
    unsafe_allow_html=True
)

st.markdown("</div>", unsafe_allow_html=True)
