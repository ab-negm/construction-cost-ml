# 📐 ConstructML — Construction Cost Estimator

A machine learning web application that predicts construction project costs using a Gradient Boosting model trained on project features like location, floor area, soil type, and workforce size.

---

## Features

| Feature | Description |
|---|---|
| 🔮 **Single Prediction** | Input project details and get an instant cost estimate with confidence range |
| 📂 **Batch Prediction** | Upload a CSV of projects and download cost predictions for all of them |
| 📊 **Model Insights** | View feature importances and model performance metrics |

---

## Tech Stack

- **Python 3.11+**
- **scikit-learn** — Gradient Boosting Regressor
- **pandas / numpy** — data processing
- **matplotlib** — charts
- **Streamlit** — web UI
- **joblib** — model serialization

---

## Getting Started

### 1. Clone and install
```bash
git clone https://github.com/YOUR_USERNAME/construction-cost-ml.git
cd construction-cost-ml
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Generate training data
```bash
python data/generate_data.py
```

### 3. Train the model
```bash
python model/train.py
```
This will print model accuracy metrics and save `model/cost_model.pkl`.

### 4. Run the app
```bash
streamlit run app.py
```

---

## Project Structure

```
construction-cost-ml/
├── app.py                      # Streamlit web application
├── requirements.txt
├── .gitignore
├── data/
│   └── generate_data.py        # Synthetic dataset generator
└── model/
    ├── train.py                # Model training script
    └── predict.py              # Prediction utilities
```

---

## Model Performance

The Gradient Boosting model achieves approximately:
- **R² score: ~0.95** on held-out test data
- **MAPE: ~5–8%** mean absolute percentage error

---

## Roadmap

- [ ] Train on real-world public construction datasets
- [ ] Add time-series cost trend analysis
- [ ] Integrate with BIM software exports
- [ ] Add materials cost breakdown prediction
- [ ] Deploy to Streamlit Cloud

---

## License

MIT
