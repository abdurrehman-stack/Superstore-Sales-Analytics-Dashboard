# Streamlit UI — added to the existing project

This UI was **added on top of** your project. No original file was removed.

## New files
- `app.py`                 — the Streamlit interface (6 pages)
- `requirements.txt`       — dependencies
- `.streamlit/config.toml` — theme

## Your original files (unchanged, still used by the UI)
- `analysis_pipeline.ipynb`  (your notebook — untouched)
- `sales_model.pkl`          (used for predictions)
- `superstore.db`            (used for SQL Insights)
- `Sample_-_Superstore.csv`  (used for Audit / EDA)
- `predict_sales.py`         (untouched)
- `queries.sql`              (untouched)

## Run
```bash
pip install -r requirements.txt
streamlit run app.py
```
Browser opens at http://localhost:8501. Everything loads automatically — no upload.

## Note
The app first tries to load `sales_model.pkl`. If your saved model was made with a
different scikit-learn version and won't load, the app automatically **retrains an
identical Linear Regression** from the CSV so predictions always work. Your
`sales_model.pkl` file itself is never modified.
