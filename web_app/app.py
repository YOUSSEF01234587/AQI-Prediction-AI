# app.py
import os
import pandas as pd
import numpy as np
import streamlit as st
import joblib
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor

st.set_page_config(page_title="AQI Prediction App", layout="wide")
st.title("Air Quality Index (AQI) Prediction")
st.markdown("""
This app predicts the AQI (Air Quality Index) for a selected city using a trained Random Forest model.
Select the city, enter the number of monitoring stations, and choose a date to see predictions and analysis.
""")

# ===== Paths =====
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.normpath(os.path.join(BASE_DIR, "..", "models", "aqi_random_forest_model.pkl"))
ENCODERS_PATH = os.path.normpath(os.path.join(BASE_DIR, "..", "models", "encoders.pkl"))
DATA_PATH = os.path.normpath(os.path.join(BASE_DIR, "..", "data", "aqi.csv"))


# ===== Load Model =====
if os.path.exists(MODEL_PATH):
    model = joblib.load(MODEL_PATH)
else:
    st.error("Model not found in 'models/aqi_random_forest_model.pkl'. Please train it first.")
    st.stop()

# ===== Load Encoders =====
if os.path.exists(ENCODERS_PATH):
    encoders = joblib.load(ENCODERS_PATH)
else:
    st.error("Encoders not found in 'models/encoders.pkl'.")
    st.stop()

# ===== Load Data =====
if os.path.exists(DATA_PATH):
    df = pd.read_csv(DATA_PATH)
else:
    st.error("Data file 'data/aqi.csv' not found.")
    st.stop()

# ===== Preprocessing =====
df['date'] = pd.to_datetime(df['date'], errors='coerce')
df['year'] = df['date'].dt.year
df['month'] = df['date'].dt.month
df['day'] = df['date'].dt.day

# ===== Sidebar Inputs =====
st.sidebar.header("Input Parameters")

# Unique states from data
states = sorted(df['state'].unique())
state_input = st.sidebar.selectbox("Select State", states)

# Cities in the selected state
areas = sorted(df[df['state'] == state_input]['area'].unique())
if not areas:
    areas = ["Unknown"]
area_input = st.sidebar.selectbox("Select City", areas)

stations_input = st.sidebar.number_input("Number of Monitoring Stations", min_value=1, max_value=50, value=2)
year_input = st.sidebar.number_input("Year", min_value=2000, max_value=2030, value=2026)
month_input = st.sidebar.number_input("Month", min_value=1, max_value=12, value=3)
day_input = st.sidebar.number_input("Day", min_value=1, max_value=31, value=24)

# Prominent pollutants and status default
pollutants = sorted(df['prominent_pollutants'].unique())
status_list = sorted(df['air_quality_status'].unique())
pollutant_input = st.sidebar.selectbox("Prominent Pollutant", pollutants)
status_input = st.sidebar.selectbox("Air Quality Status", status_list)

# ===== Helper function for safe encoding =====
def safe_encode(encoder, val):
    if val in encoder.classes_:
        return encoder.transform([val])[0]
    else:
        return 0  # default if unseen

# ===== Predict Button =====
if st.sidebar.button("Predict AQI"):
    # Encode inputs
    new_data = pd.DataFrame([{
        'state': safe_encode(encoders['state'], state_input),
        'area': safe_encode(encoders['area'], area_input),
        'number_of_monitoring_stations': stations_input,
        'prominent_pollutants': safe_encode(encoders['prominent_pollutants'], pollutant_input),
        'air_quality_status': safe_encode(encoders['air_quality_status'], status_input),
        'year': year_input,
        'month': month_input,
        'day': day_input
    }])

    # Prediction
    pred = model.predict(new_data)[0]

    # AQI Status
    if pred <= 50:
        status_text = "Good"
    elif pred <= 100:
        status_text = "Moderate"
    elif pred <= 150:
        status_text = "Unhealthy for Sensitive Groups"
    elif pred <= 200:
        status_text = "Unhealthy"
    elif pred <= 300:
        status_text = "Very Unhealthy"
    else:
        status_text = "Hazardous"

    st.success(f"Predicted AQI: {pred:.1f}")
    st.info(f"Air Quality Status: {status_text}")

    # ===== Feature Importance =====
    st.subheader("Feature Importance")
    fig, ax = plt.subplots()
    ax.bar(new_data.columns, model.feature_importances_)
    ax.set_xticklabels(new_data.columns, rotation=45)
    st.pyplot(fig)

    # ===== Historical Prediction Analysis =====
    hist_data = df[(df['state']==state_input) & (df['area']==area_input)]
    if len(hist_data) > 0:
        X_hist = hist_data[['state','area','number_of_monitoring_stations','prominent_pollutants','air_quality_status','year','month','day']].copy()
        # Encode historical categorical values
        X_hist['state'] = X_hist['state'].apply(lambda x: safe_encode(encoders['state'], x))
        X_hist['area'] = X_hist['area'].apply(lambda x: safe_encode(encoders['area'], x))
        X_hist['prominent_pollutants'] = X_hist['prominent_pollutants'].apply(lambda x: safe_encode(encoders['prominent_pollutants'], x))
        X_hist['air_quality_status'] = X_hist['air_quality_status'].apply(lambda x: safe_encode(encoders['air_quality_status'], x))
        y_hist = hist_data['aqi_value']

        y_pred_hist = model.predict(X_hist)

        # Prediction Error Histogram
        st.subheader("Prediction Error Histogram")
        fig1, ax1 = plt.subplots()
        ax1.hist(y_hist - y_pred_hist, bins=30, color='skyblue')
        st.pyplot(fig1)

        # Scatter Actual vs Predicted
        st.subheader("Actual vs Predicted Scatter Plot")
        fig2, ax2 = plt.subplots()
        ax2.scatter(y_hist, y_pred_hist, alpha=0.5)
        ax2.plot([0, 500], [0, 500], 'r--')
        ax2.set_xlabel("Actual AQI")
        ax2.set_ylabel("Predicted AQI")
        st.pyplot(fig2)
    else:
        st.warning("No historical data available for this city.")