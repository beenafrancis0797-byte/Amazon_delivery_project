# app.py
import streamlit as st
import pandas as pd
import os
import joblib

# --- Config ---
st.set_page_config(page_title="Amazon Delivery Time Predictor", layout="centered")
MODEL_PATH = os.environ.get("MODEL_PATH", "outputs/best_model.joblib")
PROCESSED_CSV = "outputs/processed_amazon_delivery.csv"
METRICS_CSV = "outputs/model_comparison.csv"

# --- Helpers ---
@st.cache_resource
def load_model(path=MODEL_PATH):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model not found at {path}. Train model first.")
    return joblib.load(path)

def load_processed_sample():
    if not os.path.exists(PROCESSED_CSV):
        raise FileNotFoundError(f"Processed data not found at {PROCESSED_CSV}. Run data_prep first.")
    df = pd.read_csv(PROCESSED_CSV)
    if df.shape[0] == 0:
        raise ValueError("Processed CSV is empty.")
    return df.iloc[0].to_dict(), df

def load_metrics():
    if os.path.exists(METRICS_CSV):
        return pd.read_csv(METRICS_CSV)
    return None

def build_input_dataframe(values: dict):
    # Ensure column order and types match what the model expects
    return pd.DataFrame([values])

# --- UI ---
st.title("🚚 Amazon Delivery Time Predictor")
st.markdown("Predict delivery time using a trained ML pipeline. Make sure `outputs/best_model.joblib` exists.")

# Model load status
try:
    model = load_model()
    st.success("✅ Model loaded from " + MODEL_PATH)
except Exception as e:
    st.error(f"Model load failed: {e}")
    st.stop()

# Optionally show model comparison metrics
metrics_df = load_metrics()
if metrics_df is not None:
    with st.expander("Model comparison metrics"):
        st.dataframe(metrics_df)

# Main input area
st.subheader("Input delivery details")

col1, col2 = st.columns(2)
with col1:
    distance_km = st.number_input("Distance (km)", min_value=0.0, max_value=200.0, value=5.0, step=0.1)
    pickup_lag_minutes = st.number_input("Pickup lag (minutes)", min_value=0.0, max_value=1000.0, value=10.0, step=1.0)
    Agent_Age = st.number_input("Agent age", min_value=16, max_value=80, value=30, step=1)
    Agent_Rating = st.number_input("Agent rating (0-5)", min_value=0.0, max_value=5.0, value=4.5, step=0.1)

with col2:
    order_hour = st.number_input("Order hour (0-23)", min_value=0, max_value=23, value=12, step=1)
    dow = st.selectbox("Day of week", ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"])
    dow_map = {"Monday":0,"Tuesday":1,"Wednesday":2,"Thursday":3,"Friday":4,"Saturday":5,"Sunday":6}
    order_dayofweek = dow_map[dow]

    Weather = st.selectbox("Weather", ["unknown","clear","cloudy","rainy","storm"])
    Traffic = st.selectbox("Traffic", ["unknown","low","medium","high"])

# second row
col3, col4 = st.columns(2)
with col3:
    Vehicle = st.selectbox("Vehicle", ["motorcycle","scooter","car","van","truck"])
    Area = st.selectbox("Area", ["urban","metropolitan","rural"])
with col4:
    Category = st.text_input("Category", value="groceries")

# Buttons: Load sample and Predict
st.write("")  # spacing
c1, c2 = st.columns([1,1])
with c1:
    if st.button("Load sample from processed data"):
        try:
            sample_dict, full_df = load_processed_sample()
            # Map and fill values into UI - we'll just display the sample and let user copy fields manually
            st.info("Sample row (first from processed CSV):")
            st.dataframe(pd.DataFrame([sample_dict]))
        except Exception as e:
            st.error(f"Could not load sample: {e}")
with c2:
    if st.button("Predict"):
        # Build payload
        payload = {
            "distance_km": float(distance_km),
            "pickup_lag_minutes": float(pickup_lag_minutes),
            "Agent_Age": int(Agent_Age),
            "Agent_Rating": float(Agent_Rating),
            "order_hour": int(order_hour),
            "order_dayofweek": int(order_dayofweek),
            "Weather": str(Weather).strip().lower(),
            "Traffic": str(Traffic).strip().lower(),
            "Vehicle": str(Vehicle).strip().lower(),
            "Area": str(Area).strip().lower(),
            "Category": str(Category).strip().lower()
        }

        try:
            input_df = build_input_dataframe(payload)
            pred = model.predict(input_df)[0]
            st.success(f"⏱️ Predicted delivery time: **{pred:.2f}** (same units as training target)")
            # show input and output
            with st.expander("Input features"):
                st.json(payload)
        except Exception as e:
            st.error(f"Prediction failed: {e}")

st.markdown("---")
st.caption("Tip: ensure your saved model is a Pipeline that includes preprocessing and the final estimator.")
