# CircularAI: Generative Intelligence for Sustainable Waste-to-Fertilizer Systems

> IoT sensor monitoring · Python ETL pipeline · ML prediction (R² = 0.928) · Interactive dashboard

**Group 6 · Hochschule Hof**  
Abhishek Jain · Shalini Nanjunda · Keerthana Narasimha Murthy · Madhur Dinesh Sharma

---

## Overview

CircularAI monitors organic waste composting facilities via IoT sensors (temperature, moisture, pH, CO₂, NH₃, O₂), runs an automated ETL pipeline, trains a ML model to predict compost quality, and visualises everything in an interactive dashboard.

| Metric | Value |
|--------|-------|
| Model R² | **0.928** |
| Sensor parameters | 6 |
| Data frequency | Hourly |
| Pipeline stages | Extract → Transform → Load → Train → Evaluate |

---

## Project Structure

```
CircularAI/
├── etl/
│   ├── extract.py        # IoT data extraction / simulation
│   ├── transform.py      # Cleaning, quality checks, feature engineering
│   └── load.py           # SQLite + Power BI Excel exports
├── models/
│   ├── train.py          # GradientBoosting regressor
│   └── evaluate.py       # Metrics, plots, predictions CSV
├── dashboard/
│   └── app.py            # Streamlit interactive dashboard
├── scripts/
│   └── run_pipeline.py   # End-to-end pipeline runner
├── tests/
│   ├── test_etl.py
│   └── test_model.py
└── requirements.txt
```

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run full pipeline (generates data, trains model, saves outputs)
cd CircularAI
python scripts/run_pipeline.py

# 3. Launch interactive dashboard
streamlit run dashboard/app.py
```

---

## ETL Pipeline

| Stage | Script | Description |
|-------|--------|-------------|
| **Extract** | `etl/extract.py` | Load CSV sensor data or simulate IoT stream |
| **Transform** | `etl/transform.py` | Quality checks, interpolation, daily aggregation, feature engineering |
| **Load** | `etl/load.py` | Write to SQLite DB + export `.xlsx` for Power BI |

### Data Quality Checks
- Missing value detection & interpolation
- Out-of-range sensor flag (WARNING / OK)
- Duplicate timestamp removal

---

## Machine Learning Model

**Algorithm:** Gradient Boosting Regressor  
**Target:** Daily compost quality index (0–100)  
**Key features:** temperature (mean/max/min), moisture, pH, CO₂, NH₃, O₂, rolling averages, interaction terms

```
R² train  ≈ 0.95+
R² test   ≈ 0.928
CV (5-fold) ≈ 0.92 ± 0.02
```

---

## Dashboard (Streamlit)

Replicates the Power BI dashboard with:
- KPI cards (quality, temperature, moisture, R², alert count)
- Quality index time series with alert threshold
- Per-sensor trend charts with optimal zone overlays
- ML actual vs predicted scatter + residual histogram
- Monthly quality bar chart
- Filterable by date range and quality threshold

**Power BI exports** (`.xlsx`) are saved to `dashboard/powerbi_exports/` after running the pipeline.

---

## Tests

```bash
pytest tests/ -v
```

---

## Sensor Parameters & Optimal Ranges

| Sensor | Unit | Optimal Range |
|--------|------|---------------|
| Temperature | °C | 55 – 65 |
| Moisture | % | 50 – 60 |
| pH | — | 6.5 – 8.0 |
| CO₂ | ppm | 400 – 2000 |
| NH₃ | ppm | 0 – 50 |
| O₂ | % | 5 – 21 |
