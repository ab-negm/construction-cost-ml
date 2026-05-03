"""
Generate synthetic construction project data for model training.
Run this once to create data/projects.csv before training.
"""

import numpy as np
import pandas as pd
import os

np.random.seed(42)
N = 2000  # number of synthetic projects

PROJECT_TYPES = ["Residential", "Commercial", "Industrial", "Infrastructure", "Renovation"]
LOCATIONS     = ["Urban", "Suburban", "Rural", "Remote"]
SOIL_TYPES    = ["Clay", "Sand", "Rock", "Mixed"]
SEASONS       = ["Spring", "Summer", "Autumn", "Winter"]

# Base cost per m² by project type (USD)
BASE_COST = {
    "Residential":    800,
    "Commercial":    1200,
    "Industrial":    1000,
    "Infrastructure": 900,
    "Renovation":    600,
}

# Location multipliers
LOCATION_MULT = {"Urban": 1.3, "Suburban": 1.1, "Rural": 0.95, "Remote": 1.2}

# Soil difficulty multipliers
SOIL_MULT = {"Clay": 1.1, "Sand": 1.0, "Rock": 1.25, "Mixed": 1.08}

# Winter penalty
SEASON_MULT = {"Spring": 1.0, "Summer": 1.05, "Autumn": 1.02, "Winter": 1.15}


def generate():
    project_type = np.random.choice(PROJECT_TYPES, N)
    location      = np.random.choice(LOCATIONS, N)
    soil_type     = np.random.choice(SOIL_TYPES, N)
    season        = np.random.choice(SEASONS, N)

    floor_area    = np.random.randint(100, 15000, N)          # m²
    num_floors    = np.random.randint(1, 20, N)
    duration_days = np.random.randint(30, 1000, N)
    num_workers   = np.random.randint(5, 300, N)
    distance_km   = np.random.randint(1, 200, N)              # distance to supply depot
    has_basement  = np.random.choice([0, 1], N, p=[0.6, 0.4])
    green_build   = np.random.choice([0, 1], N, p=[0.7, 0.3]) # LEED/BREEAM certified

    base      = np.array([BASE_COST[t] for t in project_type])
    loc_mult  = np.array([LOCATION_MULT[l] for l in location])
    soil_mult = np.array([SOIL_MULT[s] for s in soil_type])
    sea_mult  = np.array([SEASON_MULT[s] for s in season])

    cost = (
        base * floor_area * loc_mult * soil_mult * sea_mult
        + num_floors * 15000
        + duration_days * num_workers * 50
        + distance_km * 200
        + has_basement * 80000
        + green_build * 50000
        + np.random.normal(0, 20000, N)          # noise
    ).clip(min=10000)

    df = pd.DataFrame({
        "project_type": project_type,
        "location":     location,
        "soil_type":    soil_type,
        "season":       season,
        "floor_area_m2":   floor_area,
        "num_floors":      num_floors,
        "duration_days":   duration_days,
        "num_workers":     num_workers,
        "distance_to_depot_km": distance_km,
        "has_basement":    has_basement,
        "green_building":  green_build,
        "total_cost_usd":  cost.astype(int),
    })

    out = os.path.join(os.path.dirname(__file__), "projects.csv")
    df.to_csv(out, index=False)
    print(f"✅ Generated {N} projects → {out}")
    return df


if __name__ == "__main__":
    generate()
