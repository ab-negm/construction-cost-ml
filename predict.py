"""
Load the trained model and make cost predictions.
"""

import os
import joblib
import pandas as pd
import numpy as np

MODEL_PATH = os.path.join(os.path.dirname(__file__), "cost_model.pkl")

_pipeline = None  # module-level cache


def load_model():
    global _pipeline
    if _pipeline is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                "Model not found. Please run `python model/train.py` first."
            )
        _pipeline = joblib.load(MODEL_PATH)
    return _pipeline


def predict(
    project_type: str,
    location: str,
    soil_type: str,
    season: str,
    floor_area_m2: float,
    num_floors: int,
    duration_days: int,
    num_workers: int,
    distance_to_depot_km: float,
    has_basement: int,
    green_building: int,
) -> dict:
    """
    Return predicted cost and a confidence range (±15%).
    """
    pipeline = load_model()

    input_df = pd.DataFrame([{
        "project_type":          project_type,
        "location":              location,
        "soil_type":             soil_type,
        "season":                season,
        "floor_area_m2":         floor_area_m2,
        "num_floors":            num_floors,
        "duration_days":         duration_days,
        "num_workers":           num_workers,
        "distance_to_depot_km":  distance_to_depot_km,
        "has_basement":          has_basement,
        "green_building":        green_building,
    }])

    predicted = float(pipeline.predict(input_df)[0])
    low  = predicted * 0.85
    high = predicted * 1.15
    cost_per_m2 = predicted / floor_area_m2

    return {
        "predicted_cost":   predicted,
        "range_low":        low,
        "range_high":       high,
        "cost_per_m2":      cost_per_m2,
    }


def batch_predict(df: pd.DataFrame) -> pd.DataFrame:
    """Run predictions on a DataFrame of projects."""
    pipeline = load_model()
    df = df.copy()
    df["predicted_cost_usd"] = pipeline.predict(df).astype(int)
    df["cost_per_m2"]        = (df["predicted_cost_usd"] / df["floor_area_m2"]).round(2)
    return df
