# model_utils.py

from pathlib import Path
import pandas as pd
import joblib

# This is where we load all models (.pkl) from
MODEL_DIR = Path("trained_models")
models = {}

# Load all models when the app starts
for file in MODEL_DIR.glob("*.pkl"):
    model_name = file.stem  # e.g., "random_forest"
    models[model_name] = joblib.load(file)

# Preprocess the input like your model expects
def preprocess_input(input: list[float]) -> pd.DataFrame:
    # This order must match the features used during training!
    return pd.DataFrame([{
        "pclass": input[0],
        "sex": input[1],
        "age": input[2],
        "fare": input[3],
        "embarked": input[4],
        "title": input[5],
        "is_alone": input[6],
        "age*class": input[7]
    }])

# Predict with a model
def predict(model_key: str, input: list[float]) -> float:
    if model_key not in models:
        raise ValueError(f"Model {model_key} not loaded.")
    model = models[model_key]
    X = preprocess_input(input)
    proba = model.predict_proba(X)[0][1]  # Survival probability
    return round(float(proba), 3)
