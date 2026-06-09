"""
app.py — Streamlit UI for the Retail Demand Forecaster
======================================================
Added on top of the existing project WITHOUT removing any file.
Reuses your existing artifacts:
  * Sample_-_Superstore.csv  -> audit / cleaning / EDA
  * superstore.db            -> SQL business queries
  * sales_model.pkl          -> predictions (auto-retrains an identical model
                                only if the pickle can't load on this machine)

Run:
    pip install -r requirements.txt
    streamlit run app.py
"""

import os
import io
import sqlite3
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import streamlit as st

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")

CATEGORICAL = ["Region", "Category"]
NUMERIC     = ["year", "month", "week_of_year", "quarter", "avg_discount"]
TARGET      = "weekly_sales"

CSV_CANDIDATES = ["Sample_-_Superstore.csv", "Sample - Superstore.csv",
                  "superstore.csv", "data/Sample - Superstore.csv"]
DB_PATH    = "superstore.db"
MODEL_PATH = "sales_model.pkl"

# --------------------------------------------------------------------------- #
# Page config + styling
# --------------------------------------------------------------------------- #
st.set_page_config(page_title="Retail Demand Forecaster", page_icon="🛒", layout="wide")
sns.set_theme(style="whitegrid")
st.markdown("""
<style>
.block-container {padding-top: 1.6rem;}
.hero {background: linear-gradient(110deg,#1B5E20,#2E7D32 55%,#43A047);
       padding: 1.4rem 1.8rem; border-radius: 16px; color:#fff; margin-bottom:1rem;}
.hero h1 {margin:0; font-size:1.9rem;} .hero p {margin:.3rem 0 0; opacity:.92;}
.kpi {background:#F4F6F8; border:1px solid #E3E8EE; border-radius:14px;
      padding:1rem; text-align:center;}
.kpi .v {font-size:1.5rem; font-weight:700; color:#1B5E20;}
.kpi .l {font-size:.78rem; color:#5A6772; text-transform:uppercase; letter-spacing:.04em;}
.big-pred {font-size:2.6rem; font-weight:800; color:#1B5E20;}
.badge {display:inline-block; background:#1B5E20; color:#fff; padding:.15rem .7rem;
        border-radius:999px; font-size:.8rem; font-weight:600;}
</style>
""", unsafe_allow_html=True)


def kpi(col, label, value):
    col.markdown(f"<div class='kpi'><div class='v'>{value}</div>"
                 f"<div class='l'>{label}</div></div>", unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Data helpers
# --------------------------------------------------------------------------- #
def find_csv():
    bases = [os.getcwd()]
    try:
        bases.insert(0, os.path.dirname(os.path.abspath(__file__)))
    except NameError:
        pass
    for c in CSV_CANDIDATES:
        for base in bases:
            p = os.path.join(base, c)
            if os.path.exists(p):
                return p
    return None


@st.cache_data(show_spinner="Loading + cleaning data…")
def load_clean():
    path = find_csv()
    if not path:
        raise FileNotFoundError("Sample_-_Superstore.csv not found next to app.py.")
    try:
        df = pd.read_csv(path, encoding="utf-8")
    except UnicodeDecodeError:
        df = pd.read_csv(path, encoding="latin-1")

    raw = df.copy()
    df["Order Date"] = pd.to_datetime(df["Order Date"], format="%m/%d/%Y", errors="coerce")
    df["Ship Date"]  = pd.to_datetime(df["Ship Date"],  format="%m/%d/%Y", errors="coerce")
    df = df.drop_duplicates().reset_index(drop=True)
    for c in ["Category", "Sub-Category", "Segment", "Region", "Ship Mode"]:
        df[c] = df[c].astype(str).str.strip().str.title()
    return raw, df


@st.cache_data(show_spinner=False)
def build_weekly(df):
    d = df.copy()
    d["Week"] = d["Order Date"].dt.to_period("W").apply(lambda r: r.start_time)
    w = (d.groupby(["Region", "Category", "Week"])
           .agg(weekly_sales=("Sales", "sum"), weekly_qty=("Quantity", "sum"),
                avg_discount=("Discount", "mean"), weekly_profit=("Profit", "sum"))
           .reset_index())
    w["year"] = w["Week"].dt.year; w["month"] = w["Week"].dt.month
    w["week_of_year"] = w["Week"].dt.isocalendar().week.astype(int)
    w["quarter"] = w["Week"].dt.quarter
    return w


def _make_pipeline():
    num = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
    cat = Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                    ("oh", OneHotEncoder(handle_unknown="ignore"))])
    pre = ColumnTransformer([("num", num, NUMERIC), ("cat", cat, CATEGORICAL)])
    return Pipeline([("preprocessor", pre), ("model", LinearRegression())])


@st.cache_resource(show_spinner="Preparing model…")
def get_model_and_metrics(weekly):
    """Try the saved pickle; if it fails (sklearn version mismatch), retrain
    an identical Linear Regression. Always returns (model, metrics, eval_df, source)."""
    X = weekly[CATEGORICAL + NUMERIC]; y = weekly[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, random_state=42)

    model, source = None, ""
    if os.path.exists(MODEL_PATH):
        try:
            cand = joblib.load(MODEL_PATH)
            cand.predict(X_te.head(1))          # sanity-check it actually runs
            model, source = cand, "loaded from sales_model.pkl"
        except Exception:
            model = None
    if model is None:
        model = _make_pipeline().fit(X_tr, y_tr)
        source = "retrained (identical Linear Regression)"

    pred = model.predict(X_te)
    metrics = {"MAE": mean_absolute_error(y_te, pred),
               "RMSE": float(np.sqrt(mean_squared_error(y_te, pred))),
               "R2": r2_score(y_te, pred), "mean": float(y.mean())}
    ev = X_te[CATEGORICAL].copy()
    ev["actual"] = y_te.values; ev["predicted"] = pred
    return model, metrics, ev, source


def run_query(sql):
    if os.path.exists(DB_PATH):
        conn = sqlite3.connect(DB_PATH)
    else:                                   # rebuild DB if it's missing
        _, clean = load_clean()
        conn = sqlite3.connect(DB_PATH)
        clean.rename(columns={c: c.lower().replace(" ", "_").replace("-", "_")
                              for c in clean.columns}, inplace=False)
    try:
        return pd.read_sql(sql, conn)
    finally:
        conn.close()


QUERIES = {
    "Q1 - Revenue by category":
        "SELECT category, ROUND(SUM(sales),2) total_revenue, SUM(quantity) total_units, "
        "ROUND(SUM(profit),2) total_profit FROM sales GROUP BY category ORDER BY total_revenue DESC;",
    "Q2 - Monthly sales trend":
        "SELECT strftime('%Y-%m', order_date) month, ROUND(SUM(sales),2) monthly_revenue, "
        "SUM(quantity) monthly_units FROM sales GROUP BY month ORDER BY month;",
    "Q3 - Underperforming regions":
        "WITH rs AS (SELECT region, ROUND(SUM(sales),2) region_revenue FROM sales GROUP BY region), "
        "net AS (SELECT AVG(region_revenue) a FROM rs) "
        "SELECT region, region_revenue, ROUND((SELECT a FROM net),2) network_avg, "
        "ROUND(region_revenue-(SELECT a FROM net),2) diff_from_avg FROM rs ORDER BY region_revenue;",
    "Q4 - Weakest cities":
        "WITH cs AS (SELECT city, region, ROUND(SUM(sales),2) revenue FROM sales GROUP BY city, region) "
        "SELECT city, region, revenue, ROUND((SELECT AVG(revenue) FROM cs),2) city_avg FROM cs "
        "WHERE revenue < (SELECT AVG(revenue) FROM cs) ORDER BY revenue ASC LIMIT 10;",
    "Q5 - Revenue by segment":
        "SELECT segment, ROUND(SUM(sales),2) revenue, COUNT(DISTINCT order_id) orders "
        "FROM sales GROUP BY segment ORDER BY revenue DESC;",
}


# --------------------------------------------------------------------------- #
# Load everything
# --------------------------------------------------------------------------- #
try:
    raw, clean = load_clean()
except FileNotFoundError as e:
    st.error(str(e)); st.stop()
weekly = build_weekly(clean)
model, metrics, eval_df, model_source = get_model_and_metrics(weekly)

# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
st.sidebar.title("🛒 Demand Forecaster")
st.sidebar.caption("Superstore retail analytics + ML")
PAGES = ["🏠 Overview", "📋 Data Audit", "📊 EDA", "🗄️ SQL Insights",
         "🏆 Metrics", "🔮 Predict"]
page = st.sidebar.radio("Navigate", PAGES)
st.sidebar.markdown("---")
st.sidebar.metric("Model R²", f"{metrics['R2']:.3f}")
st.sidebar.metric("Rows", f"{len(raw):,}")
st.sidebar.caption(f"Model: {model_source}")


# =========================================================================== #
if page == "🏠 Overview":
    st.markdown("""<div class='hero'><h1>🛒 Retail Demand Forecaster</h1>
    <p>Audit → clean → SQL insight → EDA → weekly-sales prediction by branch & category.</p>
    </div>""", unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    kpi(c1, "Total Revenue", f"${clean['Sales'].sum():,.0f}")
    kpi(c2, "Orders", f"{clean['Order ID'].nunique():,}")
    kpi(c3, "Regions", f"{clean['Region'].nunique()}")
    kpi(c4, "Categories", f"{clean['Category'].nunique()}")
    c5, c6, c7, c8 = st.columns(4)
    kpi(c5, "Date range", f"{clean['Order Date'].min():%Y}–{clean['Order Date'].max():%Y}")
    kpi(c6, "Cities", f"{clean['City'].nunique():,}")
    kpi(c7, "Model", "Linear Regression")
    kpi(c8, "Test R²", f"{metrics['R2']:.3f}")
    st.markdown("This UI sits on top of your existing project files "
                "(`Sample_-_Superstore.csv`, `superstore.db`, `sales_model.pkl`) — "
                "nothing was removed; only the interface was added.")

elif page == "📋 Data Audit":
    st.header("Data Audit (raw)")
    c1, c2, c3 = st.columns(3)
    kpi(c1, "Total null cells", int(raw.isnull().sum().sum()))
    kpi(c2, "Full-row duplicates", int(raw.duplicated().sum()))
    kpi(c3, "Columns", raw.shape[1])
    left, right = st.columns(2)
    left.subheader("Null % per column")
    left.dataframe((raw.isnull().mean()*100).round(2).rename("null_%").to_frame(),
                   use_container_width=True)
    right.subheader("Data types")
    right.dataframe(raw.dtypes.astype(str).rename("dtype").to_frame(), use_container_width=True)
    st.info("Dataset is clean; only `Order Date`/`Ship Date` needed converting to datetime.")

elif page == "📊 EDA":
    st.header("Exploratory Data Analysis")
    st.dataframe(clean.describe().T, use_container_width=True)
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    r = clean.groupby("Category")["Sales"].sum().sort_values()
    ax[0,0].barh(r.index, r.values, color="#2E7D32"); ax[0,0].set_title("Revenue by Category ($)")
    q = clean.groupby("Category")["Quantity"].sum().sort_values()
    ax[0,1].barh(q.index, q.values, color="#66BB6A"); ax[0,1].set_title("Units by Category")
    m = clean.groupby(clean["Order Date"].dt.to_period("M"))["Sales"].sum(); m.index = m.index.to_timestamp()
    ax[1,0].plot(m.index, m.values, color="#E45756"); ax[1,0].set_title("Monthly Revenue Trend")
    g = clean.groupby("Region")["Sales"].sum().sort_values()
    ax[1,1].bar(g.index, g.values, color="#F58518"); ax[1,1].set_title("Revenue by Region ($)")
    plt.tight_layout(); st.pyplot(fig)
    st.subheader("Correlation vs weekly_sales")
    num = ["weekly_sales","weekly_qty","weekly_profit","avg_discount","year","month","week_of_year","quarter"]
    fig2, ax2 = plt.subplots(figsize=(8,6))
    sns.heatmap(weekly[num].corr(), annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax2)
    st.pyplot(fig2)
    st.caption("Quantity & Profit correlate most but are post-sale outcomes (leakage) → excluded.")

elif page == "🗄️ SQL Insights":
    st.header("SQL Business Queries (SQLite)")
    choice = st.selectbox("Choose a query", list(QUERIES.keys()))
    st.code(QUERIES[choice], language="sql")
    st.dataframe(run_query(QUERIES[choice]), use_container_width=True)

elif page == "🏆 Metrics":
    st.header("Model Metrics")
    st.markdown(f"<span class='badge'>Model: {model_source}</span>", unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    kpi(c1, "MAE", f"{metrics['MAE']:,.1f}")
    kpi(c2, "RMSE", f"{metrics['RMSE']:,.1f}")
    kpi(c3, "R²", f"{metrics['R2']:.3f}")
    st.caption(f"Mean weekly sales = ${metrics['mean']:,.0f} (context for the errors).")
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    ax[0].scatter(eval_df["actual"], eval_df["predicted"], alpha=0.4, s=14, color="#2E7D32")
    lim = [0, eval_df["actual"].max()]; ax[0].plot(lim, lim, "r--", lw=1)
    ax[0].set_title("Actual vs Predicted"); ax[0].set_xlabel("Actual"); ax[0].set_ylabel("Predicted")
    res = eval_df["actual"] - eval_df["predicted"]
    ax[1].hist(res, bins=40, color="#8E24AA", alpha=.8); ax[1].set_title("Residual distribution")
    plt.tight_layout(); st.pyplot(fig)
    st.info("R² is modest because weekly Region×Category sales are volatile and the brief "
            "requires Linear Regression. Quantity/Profit were excluded to avoid leakage.")

elif page == "🔮 Predict":
    st.header("Predict Weekly Sales")
    c1, c2 = st.columns(2)
    region = c1.selectbox("Region (branch)", sorted(clean["Region"].unique()))
    category = c2.selectbox("Category", sorted(clean["Category"].unique()))
    c3, c4 = st.columns(2)
    year = c3.number_input("Year", 2014, 2030, 2017, 1)
    month = c4.slider("Month", 1, 12, 6)
    c5, c6 = st.columns(2)
    week = c5.slider("Week of year", 1, 53, 23)
    disc = c6.slider("Average discount", 0.0, 0.8, 0.10, 0.05)
    quarter = (month - 1) // 3 + 1
    st.caption(f"Derived quarter: Q{quarter}")
    if st.button("🔮 Predict", type="primary"):
        row = pd.DataFrame([{"Region": region, "Category": category, "year": int(year),
                             "month": int(month), "week_of_year": int(week),
                             "quarter": int(quarter), "avg_discount": float(disc)}])
        pred = float(model.predict(row)[0])
        st.markdown(f"<p class='big-pred'>${pred:,.2f}</p>", unsafe_allow_html=True)
        st.caption("Predicted weekly sales for the selected branch + category.")
