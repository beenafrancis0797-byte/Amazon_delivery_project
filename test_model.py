import joblib
import pandas as pd

# Load the trained pipeline
model = joblib.load("outputs/best_model.joblib")
print("Loaded model type:", type(model))

# Sample input for a quick prediction
sample = {
    "distance_km": 5.0,
    "pickup_lag_minutes": 10.0,
    "Agent_Age": 30,
    "Agent_Rating": 4.5,
    "order_hour": 12,
    "order_dayofweek": 2,
    "Weather": "unknown",
    "Traffic": "medium",
    "Vehicle": "motorcycle",
    "Area": "urban",
    "Category": "groceries"
}

df = pd.DataFrame([sample])
prediction = model.predict(df)
print("Sample prediction:", float(prediction[0]))
