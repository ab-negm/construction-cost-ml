import streamlit as st
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import io

from model.predict import predict, batch_predict, load_model

st.set_page_config(
    page_title="ConstructML — Cost Estimator",
    page_icon="📐",
    layout="wide"
)

st.markdown("""
    <style>
    .main-title { font-size: 2.2rem; font-weight: 700; color: #1a1a2e; }
    .subtitle   { font-size: 1rem; color: #555; margin-bottom: 1.5rem; }
    .metric-box {
        background: #fff8f2;
        border: 2px solid #e67e22;
        border-radius: 8px;
        padding: 1.2rem;
        text-align: center;
    }
    .metric-label { font-size: 0.85rem; color: #888; }
    .metric-value { font-size: 1.8rem; font-weight: 700; color: #e67e22; }
    </style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-title">📐 ConstructML — Cost Estimator</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Machine learning-powered construction cost prediction</div>', unsafe_allow_html=True)

# Model health check
MODEL_PATH = os.path.join("model", "cost_model.pkl")
if not os.path.exists(MODEL_PATH):
    st.error(
        "⚠️ No trained model found. Please run `python model/train.py` first.",
        icon="🚨"
    )
    st.code("python model/train.py", language="bash")
    st.stop()

tab1, tab2, tab3 = st.tabs(["🔮 Single Prediction", "📂 Batch Prediction (CSV)", "📊 Model Insights"])

# ── Tab 1: Single Prediction ──────────────────────────────────────────────────
with tab1:
    st.header("Estimate Project Cost")
    st.write("Fill in your project details and the ML model will predict the total construction cost.")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("Project Details")
        project_type = st.selectbox("Project Type", ["Residential", "Commercial", "Industrial", "Infrastructure", "Renovation"])
        location     = st.selectbox("Location Type", ["Urban", "Suburban", "Rural", "Remote"])
        floor_area   = st.number_input("Total Floor Area (m²)", min_value=50, max_value=50000, value=500, step=50)
        num_floors   = st.number_input("Number of Floors", min_value=1, max_value=50, value=3)

    with col2:
        st.subheader("Site Conditions")
        soil_type    = st.selectbox("Soil Type", ["Clay", "Sand", "Rock", "Mixed"])
        season       = st.selectbox("Construction Season", ["Spring", "Summer", "Autumn", "Winter"])
        has_basement = st.toggle("Includes Basement", value=False)
        green_build  = st.toggle("Green Building Certified (LEED/BREEAM)", value=False)

    with col3:
        st.subheader("Resources")
        num_workers  = st.number_input("Number of Workers", min_value=1, max_value=500, value=30)
        duration     = st.number_input("Project Duration (days)", min_value=30, max_value=1500, value=180)
        distance     = st.number_input("Distance to Nearest Depot (km)", min_value=1, max_value=500, value=25)

    st.divider()

    if st.button("🔮 Predict Cost", type="primary"):
        result = predict(
            project_type=project_type,
            location=location,
            soil_type=soil_type,
            season=season,
            floor_area_m2=floor_area,
            num_floors=num_floors,
            duration_days=duration,
            num_workers=num_workers,
            distance_to_depot_km=distance,
            has_basement=int(has_basement),
            green_building=int(green_build),
        )

        c1, c2, c3, c4 = st.columns(4)
        def metric(col, label, value):
            col.markdown(f"""
                <div class="metric-box">
                    <div class="metric-label">{label}</div>
                    <div class="metric-value">{value}</div>
                </div>""", unsafe_allow_html=True)

        metric(c1, "Predicted Total Cost",  f"${result['predicted_cost']:,.0f}")
        metric(c2, "Optimistic Estimate",   f"${result['range_low']:,.0f}")
        metric(c3, "Conservative Estimate", f"${result['range_high']:,.0f}")
        metric(c4, "Cost per m²",           f"${result['cost_per_m2']:,.0f}")

        # Bar chart
        st.markdown("#### Cost Range Visualisation")
        fig, ax = plt.subplots(figsize=(8, 2.5))
        labels  = ["Optimistic", "ML Prediction", "Conservative"]
        values  = [result["range_low"], result["predicted_cost"], result["range_high"]]
        colors  = ["#2ecc71", "#e67e22", "#e74c3c"]
        bars = ax.barh(labels, values, color=colors, height=0.5)
        ax.bar_label(bars, labels=[f"${v:,.0f}" for v in values], padding=5)
        ax.set_xlabel("Cost (USD)")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.set_xlim(0, result["range_high"] * 1.2)
        st.pyplot(fig)
        plt.close()

# ── Tab 2: Batch Prediction ───────────────────────────────────────────────────
with tab2:
    st.header("Batch Cost Estimation via CSV Upload")
    st.write("Upload a CSV file with multiple projects and get predictions for all of them at once.")

    sample = pd.DataFrame([{
        "project_type": "Residential", "location": "Urban", "soil_type": "Clay",
        "season": "Summer", "floor_area_m2": 350, "num_floors": 2,
        "duration_days": 150, "num_workers": 20, "distance_to_depot_km": 10,
        "has_basement": 0, "green_building": 1
    }])

    st.download_button(
        "📥 Download Sample CSV Template",
        data=sample.to_csv(index=False),
        file_name="sample_projects.csv",
        mime="text/csv"
    )

    uploaded = st.file_uploader("Upload your CSV", type=["csv"])

    if uploaded:
        df = pd.read_csv(uploaded)
        st.write(f"**{len(df)} projects loaded.** Preview:")
        st.dataframe(df.head())

        if st.button("Run Batch Prediction", type="primary"):
            with st.spinner("Running predictions..."):
                results_df = batch_predict(df)
            st.success("Done!")
            st.dataframe(results_df[["project_type", "location", "floor_area_m2",
                                     "predicted_cost_usd", "cost_per_m2"]])
            st.download_button(
                "📥 Download Results as CSV",
                data=results_df.to_csv(index=False),
                file_name="predicted_costs.csv",
                mime="text/csv"
            )

# ── Tab 3: Model Insights ─────────────────────────────────────────────────────
with tab3:
    st.header("Model Insights")
    st.write("Understand what the model has learned and how it makes predictions.")

    PLOT_PATH = os.path.join("model", "feature_importance.png")
    if os.path.exists(PLOT_PATH):
        st.image(PLOT_PATH, caption="Feature Importance — top drivers of construction cost")
    else:
        st.info("Feature importance chart will appear here after training. Run `python model/train.py`.")

    st.divider()
    st.subheader("About the Model")
    st.markdown("""
| Property | Value |
|---|---|
| Algorithm | Gradient Boosting Regressor |
| Training samples | 1,600 (80% of 2,000 synthetic projects) |
| Validation | 5-fold cross-validation |
| Key metric | R² score & Mean Absolute Error (MAE) |
| Typical accuracy | ~95% R² on test set |

**Features used:** project type, location, soil conditions, season, floor area, floors, 
duration, workforce size, depot distance, basement presence, green certification.
""")
