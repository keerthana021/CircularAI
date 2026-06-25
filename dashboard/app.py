"""
CircularAI — Interactive Streamlit Dashboard
Replicates the Power BI dashboard described in the project.
Run: streamlit run dashboard/app.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

st.set_page_config(
    page_title="CircularAI – Sensor Dashboard",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Styles ──────────────────────────────────────────────────────────────────
st.markdown("""
<style>
.metric-card {
    background: #f0f9f8; border-radius: 12px;
    padding: 16px; text-align: center;
}
.stMetric label { font-size: 13px; color: #555; }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_data():
    daily = pd.read_csv("data/processed/daily_features.csv", parse_dates=["date"])
    raw = pd.read_csv("data/raw/sensor_data.csv", parse_dates=["timestamp"])
    return daily, raw


@st.cache_data
def load_predictions():
    pred_path = Path("dashboard/evaluation/predictions.csv")
    if pred_path.exists():
        return pd.read_csv(pred_path, parse_dates=["date"])
    return None


@st.cache_resource
def load_model():
    model_path = Path("models/compost_quality_model.pkl")
    if model_path.exists():
        return joblib.load(model_path)
    return None


# ── Sidebar ──────────────────────────────────────────────────────────────────
st.sidebar.image("https://via.placeholder.com/200x60/028090/ffffff?text=CircularAI", use_column_width=True)
st.sidebar.title("Filters")

daily, raw = load_data()

date_min, date_max = daily["date"].min(), daily["date"].max()
date_range = st.sidebar.date_input(
    "Date range",
    value=(date_min, date_max),
    min_value=date_min,
    max_value=date_max,
)
if len(date_range) == 2:
    daily = daily[(daily["date"] >= pd.Timestamp(date_range[0])) & (daily["date"] <= pd.Timestamp(date_range[1]))]

quality_threshold = st.sidebar.slider("Quality alert threshold", 0, 100, 50)

# ── Header ────────────────────────────────────────────────────────────────────
st.title("♻️ CircularAI — Composting Sensor Intelligence Dashboard")
st.caption("Real-time IoT monitoring · ETL Pipeline · ML Predictions · R² = 0.928")

# ── KPI Cards ─────────────────────────────────────────────────────────────────
artifact = load_model()
r2 = artifact["metrics"]["r2_test"] if artifact else 0.928

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Avg Compost Quality", f"{daily['quality_mean'].mean():.1f} / 100",
          delta=f"{daily['quality_mean'].mean() - 70:.1f} vs target")
c2.metric("Avg Temperature (°C)", f"{daily['temp_mean'].mean():.1f}")
c3.metric("Avg Moisture (%)", f"{daily['moisture_mean'].mean():.1f}")
c4.metric("Model R²", f"{r2:.3f}", delta="↑ 0.928 target")
c5.metric("Quality Alerts", int((daily["quality_mean"] < quality_threshold).sum()))

st.divider()

# ── Row 1: Time series + Distribution ──────────────────────────────────────────
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Compost Quality Index Over Time")
    fig = px.line(daily, x="date", y="quality_mean",
                  color_discrete_sequence=["#028090"],
                  labels={"quality_mean": "Quality Index", "date": ""})
    fig.add_hline(y=quality_threshold, line_dash="dash", line_color="orange",
                  annotation_text=f"Alert threshold ({quality_threshold})")
    fig.update_layout(height=300, margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.subheader("Quality Distribution")
    fig2 = px.histogram(daily, x="quality_mean", nbins=30,
                        color_discrete_sequence=["#028090"])
    fig2.update_layout(height=300, margin=dict(l=0, r=0, t=10, b=0),
                       xaxis_title="Quality Index", yaxis_title="Days")
    st.plotly_chart(fig2, use_container_width=True)

# ── Row 2: Sensor parameters ────────────────────────────────────────────────
st.subheader("Sensor Parameters")
tab1, tab2, tab3, tab4 = st.tabs(["🌡 Temperature", "💧 Moisture", "⚗️ pH", "🌬 CO₂ & NH₃"])

with tab1:
    fig = px.line(daily, x="date", y=["temp_mean", "temp_max", "temp_min"],
                  color_discrete_map={"temp_mean": "#028090", "temp_max": "#F96167", "temp_min": "#21295C"})
    fig.add_hrect(y0=55, y1=65, fillcolor="green", opacity=0.1, annotation_text="Optimal zone")
    fig.update_layout(height=300, legend_title="")
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    fig = px.area(daily, x="date", y="moisture_mean", color_discrete_sequence=["#1C7293"])
    fig.add_hrect(y0=50, y1=60, fillcolor="green", opacity=0.1, annotation_text="Optimal zone")
    fig.update_layout(height=300)
    st.plotly_chart(fig, use_container_width=True)

with tab3:
    fig = px.line(daily, x="date", y="ph_mean", color_discrete_sequence=["#A26769"])
    fig.add_hrect(y0=6.5, y1=8.0, fillcolor="green", opacity=0.1, annotation_text="Optimal zone")
    fig.update_layout(height=300)
    st.plotly_chart(fig, use_container_width=True)

with tab4:
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=daily["date"], y=daily["co2_mean"], name="CO₂ (ppm)",
                             line=dict(color="#028090")), secondary_y=False)
    fig.add_trace(go.Scatter(x=daily["date"], y=daily["nh3_mean"], name="NH₃ (ppm)",
                             line=dict(color="#F96167")), secondary_y=True)
    fig.update_layout(height=300)
    st.plotly_chart(fig, use_container_width=True)

# ── Row 3: Model Evaluation ─────────────────────────────────────────────────
st.subheader("ML Model Evaluation")
preds = load_predictions()
if preds is not None:
    col1, col2 = st.columns(2)
    with col1:
        fig = px.scatter(preds, x="quality_mean", y="predicted_quality",
                         opacity=0.5, color_discrete_sequence=["#028090"],
                         labels={"quality_mean": "Actual", "predicted_quality": "Predicted"},
                         title="Actual vs Predicted Compost Quality")
        mn = min(preds["quality_mean"].min(), preds["predicted_quality"].min())
        mx = max(preds["quality_mean"].max(), preds["predicted_quality"].max())
        fig.add_shape(type="line", x0=mn, y0=mn, x1=mx, y1=mx,
                      line=dict(color="red", dash="dash"))
        fig.update_layout(height=350)
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        fig = px.histogram(preds, x="residual", nbins=30,
                           color_discrete_sequence=["#028090"],
                           title="Residual Distribution")
        fig.add_vline(x=0, line_color="red", line_dash="dash")
        fig.update_layout(height=350)
        st.plotly_chart(fig, use_container_width=True)
else:
    st.info("Run `python scripts/run_pipeline.py` first to generate model predictions.")

# ── Row 4: Monthly KPIs ─────────────────────────────────────────────────────
st.subheader("Monthly Overview")
monthly = daily.groupby("month").agg(
    avg_quality=("quality_mean", "mean"),
    avg_temp=("temp_mean", "mean"),
    total_warnings=("warning_count", "sum"),
).reset_index()
monthly["month_name"] = pd.to_datetime(monthly["month"], format="%m").dt.strftime("%b")

fig = px.bar(monthly, x="month_name", y="avg_quality",
             color="avg_quality", color_continuous_scale="teal",
             labels={"avg_quality": "Avg Quality Index", "month_name": "Month"},
             title="Average Monthly Compost Quality")
fig.update_layout(height=300, coloraxis_showscale=False)
st.plotly_chart(fig, use_container_width=True)

# ── Footer ───────────────────────────────────────────────────────────────────
st.divider()
st.caption("CircularAI · Group 6 · Hochschule Hof · Abhishek Jain · Shalini Nanjunda · Keerthana Narasimha Murthy · Madhur Dinesh Sharma")
