"""
predict_sales.py
----------------
Standalone predictor for the Retail Demand Forecaster.

Loads the trained Scikit-Learn pipeline saved in `sales_model.pkl` and returns
a weekly sales ($) prediction for a given (Region, Category) plus time/discount
features. Because the *entire* pipeline (imputation + scaling + one-hot
encoding + Linear Regression) is saved, no manual preprocessing is needed.

Usage:
    from predict_sales import predict_sales
    predict_sales({
        "Region": "West", "Category": "Technology",
        "year": 2017, "month": 6, "week_of_year": 23,
        "quarter": 2, "avg_discount": 0.10,
    })

Or run directly:
    python predict_sales.py
"""

import os
import joblib
import pandas as pd

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sales_model.pkl")

# Exact feature names the pipeline was trained on.
REQUIRED_FEATURES = [
    "Region", "Category",
    "year", "month", "week_of_year", "quarter", "avg_discount",
]

# Cache so the model is loaded from disk only once.
_model = None


def _load_model():
    global _model
    if _model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"Model file not found at '{MODEL_PATH}'. "
                "Run analysis_pipeline.ipynb first to generate sales_model.pkl."
            )
        _model = joblib.load(MODEL_PATH)
    return _model


def predict_sales(features: dict) -> float:
    """
    Predict weekly sales ($) from a dictionary of input feature values.

    Parameters
    ----------
    features : dict
        Must contain: Region, Category, year, month, week_of_year,
        quarter, avg_discount.

    Returns
    -------
    float
        Predicted weekly sales in dollars.
    """
    missing = [f for f in REQUIRED_FEATURES if f not in features]
    if missing:
        raise ValueError(f"Missing required feature(s): {missing}")

    model = _load_model()
    row = pd.DataFrame([{f: features[f] for f in REQUIRED_FEATURES}])
    prediction = float(model.predict(row)[0])
    return round(prediction, 2)


if __name__ == "__main__":
    sample_input = {
        "Region": "West",
        "Category": "Technology",
        "year": 2017,
        "month": 6,
        "week_of_year": 23,
        "quarter": 2,
        "avg_discount": 0.10,
    }
    result = predict_sales(sample_input)
    print("Input features :", sample_input)
    print(f"Predicted weekly sales: ${result:,.2f}")
