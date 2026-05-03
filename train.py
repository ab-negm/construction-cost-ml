"""
Train a Gradient Boosting regression model to predict construction costs.
Saves the trained model pipeline to model/cost_model.pkl
Run: python model/train.py
"""

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT      = os.path.dirname(os.path.dirname(__file__))
DATA_PATH = os.path.join(ROOT, "data", "projects.csv")
MODEL_DIR = os.path.join(ROOT, "model")
MODEL_PATH = os.path.join(MODEL_DIR, "cost_model.pkl")
PLOT_PATH  = os.path.join(MODEL_DIR, "feature_importance.png")

# ── Features ───────────────────────────────────────────────────────────────────
CAT_FEATURES = ["project_type", "location", "soil_type", "season"]
NUM_FEATURES = [
    "floor_area_m2", "num_floors", "duration_days",
    "num_workers", "distance_to_depot_km", "has_basement", "green_building"
]
TARGET = "total_cost_usd"


def load_data():
    if not os.path.exists(DATA_PATH):
        print("⚠️  Data not found. Generating now...")
        import sys
        sys.path.insert(0, ROOT)
        from data.generate_data import generate
        generate()
    return pd.read_csv(DATA_PATH)


def build_pipeline():
    preprocessor = ColumnTransformer(transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_FEATURES),
        ("num", StandardScaler(), NUM_FEATURES),
    ])

    model = GradientBoostingRegressor(
        n_estimators=300,
        learning_rate=0.08,
        max_depth=5,
        subsample=0.8,
        random_state=42,
    )

    return Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("regressor", model),
    ])


def evaluate(pipeline, X_test, y_test):
    preds = pipeline.predict(X_test)
    mae   = mean_absolute_error(y_test, preds)
    r2    = r2_score(y_test, preds)
    mape  = np.mean(np.abs((y_test - preds) / y_test)) * 100
    print(f"\n📊 Test Results")
    print(f"   MAE  : ${mae:,.0f}")
    print(f"   R²   : {r2:.4f}")
    print(f"   MAPE : {mape:.2f}%")
    return mae, r2, mape


def plot_feature_importance(pipeline, cat_features, num_features):
    ohe_names = (pipeline.named_steps["preprocessor"]
                 .named_transformers_["cat"]
                 .get_feature_names_out(cat_features))
    all_features = list(ohe_names) + num_features
    importances  = pipeline.named_steps["regressor"].feature_importances_

    fi = pd.Series(importances, index=all_features).sort_values(ascending=True).tail(15)

    fig, ax = plt.subplots(figsize=(8, 6))
    fi.plot(kind="barh", ax=ax, color="#e67e22")
    ax.set_title("Top 15 Feature Importances", fontsize=14, fontweight="bold")
    ax.set_xlabel("Importance Score")
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(PLOT_PATH, dpi=150)
    plt.close()
    print(f"📈 Feature importance chart saved → {PLOT_PATH}")


def train():
    print("🔧 Loading data...")
    df = load_data()
    print(f"   {len(df)} projects loaded.")

    X = df[CAT_FEATURES + NUM_FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print("🚀 Training Gradient Boosting model...")
    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    cv_scores = cross_val_score(pipeline, X_train, y_train, cv=5, scoring="r2")
    print(f"   Cross-val R² : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    evaluate(pipeline, X_test, y_test)
    plot_feature_importance(pipeline, CAT_FEATURES, NUM_FEATURES)

    joblib.dump(pipeline, MODEL_PATH)
    print(f"\n✅ Model saved → {MODEL_PATH}")


if __name__ == "__main__":
    train()
