# src/train_model.py
import pandas as pd
from sklearn.model_selection import train_test_split
from src.features import build_preprocessor
from src.models import train_basic_models, evaluate_model, save_model

# 1️⃣ Load the cleaned data
df = pd.read_csv("outputs/processed_amazon_delivery.csv")
print("✅ Loaded data:", df.shape)

# 2️⃣ Define target and features
target = "Delivery_Time"
if target not in df.columns:
    raise ValueError("⚠️ 'Delivery_Time' column missing in dataset!")

y = df[target]
X = df.drop(columns=[target])

# Numeric and categorical feature lists
num_cols = ["distance_km", "pickup_lag_minutes", "Agent_Age", "Agent_Rating", "order_hour", "order_dayofweek"]
cat_cols = ["Weather", "Traffic", "Vehicle", "Area", "Category"]

# 3️⃣ Split train/test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("Train:", X_train.shape, " Test:", X_test.shape)

# 4️⃣ Build preprocessing pipeline
preprocessor = build_preprocessor(num_cols, cat_cols)

# 5️⃣ Train models
models = train_basic_models(preprocessor, X_train, y_train)

# 6️⃣ Evaluate models
results = []
for name, model in models.items():
    metrics = evaluate_model(name, model, X_test, y_test)
    results.append(metrics)
    print(f"{name}: RMSE={metrics['rmse']:.2f}, MAE={metrics['mae']:.2f}, R2={metrics['r2']:.3f}")

# 7️⃣ Pick best model by lowest RMSE
best = min(results, key=lambda x: x["rmse"])
best_name = best["model"]
best_model = models[best_name]
print(f"\n🏆 Best Model: {best_name} (RMSE={best['rmse']:.2f}, R2={best['r2']:.3f})")

# 8️⃣ Save best model
save_model(best_model, "outputs/best_model.joblib")
print("✅ Training complete — model saved at outputs/best_model.joblib")
