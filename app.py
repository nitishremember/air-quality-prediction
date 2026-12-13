import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(page_title="Air Quality Prediction", page_icon="🌫️", layout="wide")
st.title("🌫️ Air Quality Prediction")
st.caption("Machine Learning project | Predict PM2.5 concentration and estimate an air-quality category")

DATA_PATH = Path(__file__).parent / "air_quality_sample.csv"
FEATURES = ["PM10", "NO2", "SO2", "CO", "O3", "temperature", "humidity", "wind_speed"]

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

@st.cache_resource
def train_model():
    data = load_data().dropna(subset=FEATURES + ["PM2_5"])
    X, y = data[FEATURES], data["PM2_5"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model = RandomForestRegressor(n_estimators=250, random_state=42, min_samples_leaf=2)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    metrics = {
        "MAE": mean_absolute_error(y_test, pred),
        "RMSE": np.sqrt(mean_squared_error(y_test, pred)),
        "R²": r2_score(y_test, pred),
    }
    return model, metrics, data

def category(pm25):
    # Indicative PM2.5 concentration bands (µg/m³); not an official CPCB AQI calculation.
    if pm25 <= 30: return "Good"
    if pm25 <= 60: return "Satisfactory"
    if pm25 <= 90: return "Moderate"
    if pm25 <= 120: return "Poor"
    if pm25 <= 250: return "Very Poor"
    return "Severe"

model, metrics, data = train_model()
with st.sidebar:
    st.header("Project information")
    st.write("Model: Random Forest Regressor")
    st.write(f"Training records: {len(data):,}")
    st.info("This repository includes illustrative synthetic sample data. Replace it with validated monitoring-station data for real-world use.")

left, right = st.columns([1.1, 1])
with left:
    st.subheader("Enter environmental readings")
    c1, c2 = st.columns(2)
    with c1:
        pm10 = st.number_input("PM10 (µg/m³)", 0.0, 1000.0, 90.0)
        no2 = st.number_input("NO₂ (µg/m³)", 0.0, 500.0, 35.0)
        so2 = st.number_input("SO₂ (µg/m³)", 0.0, 500.0, 12.0)
        co = st.number_input("CO (mg/m³)", 0.0, 50.0, 0.8)
    with c2:
        o3 = st.number_input("O₃ (µg/m³)", 0.0, 500.0, 40.0)
        temperature = st.number_input("Temperature (°C)", -10.0, 60.0, 28.0)
        humidity = st.number_input("Relative humidity (%)", 0.0, 100.0, 55.0)
        wind_speed = st.number_input("Wind speed (km/h)", 0.0, 150.0, 8.0)

    if st.button("Predict air quality", type="primary", use_container_width=True):
        row = pd.DataFrame([[pm10, no2, so2, co, o3, temperature, humidity, wind_speed]], columns=FEATURES)
        prediction = max(0.0, float(model.predict(row)[0]))
        st.session_state["prediction"] = prediction

with right:
    st.subheader("Prediction")
    if "prediction" in st.session_state:
        value = st.session_state["prediction"]
        st.metric("Estimated PM2.5", f"{value:.1f} µg/m³")
        st.markdown(f"### Category: **{category(value)}**")
        st.caption("Category is an indicative PM2.5 band, not the official CPCB AQI.")
    else:
        st.info("Enter readings and click **Predict air quality** to view the model output.")

st.divider()
st.subheader("Model performance on held-out sample data")
m1, m2, m3 = st.columns(3)
m1.metric("MAE", f"{metrics['MAE']:.2f} µg/m³")
m2.metric("RMSE", f"{metrics['RMSE']:.2f} µg/m³")
m3.metric("R²", f"{metrics['R²']:.3f}")
st.caption("Metrics are calculated from the included synthetic dataset and are for demonstrating the workflow only.")

st.subheader("Sample data overview")
st.dataframe(data.head(10), use_container_width=True)
st.subheader("PM2.5 distribution")
st.bar_chart(data["PM2_5"].round(-1).value_counts().sort_index())
