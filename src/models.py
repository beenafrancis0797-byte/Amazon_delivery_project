# src/models.py
import joblib
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb

def train_basic_models(preprocessor, X_train, y_train):
    """Train a few baseline regression models."""
    models = {
        "LinearRegression": LinearRegression(),
        "RandomForest": RandomForestRegressor(n_estimators=100, random_state=42),
        "XGBoost": xgb.XGBRegressor(
            objective="reg:squarederror",
            random_state=42,
            n_estimators=200,
            learning_rate=0.1
        )
    }
    trained_models = {}
    for name, regressor in models.items():
        pipeline = Pipeline([
            ('preprocessor', preprocessor),
            ('model', regressor)
        ])
        pipeline.fit(X_train, y_train)
        trained_models[name] = pipeline
    return trained_models

def evaluate_model(name, model, X_test, y_test):
    """Evaluate a model and return metrics (compatible with older sklearn)."""
    preds = model.predict(X_test)
    mse = mean_squared_error(y_test, preds)        # plain MSE
    rmse = mse ** 0.5                              # sqrt -> RMSE (no squared kwarg)
    return {
        "model": name,
        "rmse": rmse,
        "mae": mean_absolute_error(y_test, preds),
        "r2": r2_score(y_test, preds)
    }

def save_model(model, path="outputs/best_model.joblib"):
    """Save trained model to disk."""
    joblib.dump(model, path)
    print(f"✅ Saved model to {path}")
