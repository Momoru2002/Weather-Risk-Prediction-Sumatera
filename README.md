<h1 align="center">🌦️ Weather Risk Prediction — Sumatera</h1>

<p align="center">
  <b>NASA POWER × NOAA GHCN Daily → Prophet Forecasting → SVM Risk Classification</b>
</p>

<p align="center">
  <img src="https://readme-typing-svg.demolab.com?font=JetBrains+Mono&weight=600&size=18&duration=3000&pause=900&color=3B82F6&center=true&vCenter=true&width=750&lines=Forecasting+weather+risk+across+Sumatera.;NASA+POWER+%2B+NOAA+GHCN+daily+data.;Prophet+time-series+forecasting.;SVM-based+risk+classification+(AMAN%2FWASPADA%2FBAHAYA)."/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3B82F6?style=flat-square&logo=python&logoColor=white">
  <img src="https://img.shields.io/badge/Prophet-Forecasting-3B82F6?style=flat-square">
  <img src="https://img.shields.io/badge/Scikit--Learn-SVM-3B82F6?style=flat-square&logo=scikitlearn&logoColor=white">
  <img src="https://img.shields.io/badge/Data-NASA%20POWER%20%7C%20NOAA%20GHCN-3B82F6?style=flat-square">
  <img src="https://img.shields.io/badge/License-MIT-3B82F6?style=flat-square">
</p>

<br>

## About

**Weather Risk Prediction** is an end-to-end pipeline that forecasts short-term weather conditions across Sumatera, Indonesia, and classifies each day into a risk level — **AMAN (safe)**, **WASPADA (caution)**, or **BAHAYA (danger)** — based on rainfall, wind speed, and temperature.

The pipeline combines two public data sources — **NASA POWER** (satellite-derived daily meteorology, 4 representative provincial points) and **NOAA GHCN Daily** (ground station observations across Sumatera) — cleans and merges them into a single daily time series, forecasts the next 30 days with **Prophet**, and classifies the forecasted days with an **SVM (Support Vector Machine)** trained on historical risk labels.

Built as part of an applied ML coursework project, later hardened with bug fixes to the raw-data parsing and aggregation logic (see [Data Quality Fixes](#-data-quality-fixes-applied) below).

<br>

## Pipeline Overview

```text
┌──────────────────┐     ┌──────────────────┐
│   NOAA GHCN       │     │   NASA POWER      │
│   (28 stations,   │     │   (4 provinces:   │
│   .dly raw files)  │     │   Riau, Jambi,     │
│                    │     │   Bengkulu, Sumsel)│
└─────────┬──────────┘     └─────────┬──────────┘
          │ fixed-width parsing      │ REST API
          │ + per-station mean       │ + province mean
          ▼                          ▼
┌────────────────────────────────────────────────┐
│         Merge on date → clean → interpolate      │
│              (single daily time series)           │
└─────────────────────┬────────────────────────────┘
                       │
          ┌────────────┴─────────────┐
          ▼                           ▼
┌────────────────────┐      ┌─────────────────────┐
│  Rule-based labeling │      │  Prophet forecasting │
│  (AMAN/WASPADA/       │      │  (30 days ahead:      │
│   BAHAYA)              │      │  rain, wind, temp)     │
└──────────┬────────────┘      └───────────┬──────────┘
           │                                │
           ▼                                ▼
   ┌───────────────────────────────────────────────┐
   │        SVM classifier (trained on history)       │
   │     → predicts risk label for next 30 days        │
   └───────────────────────────────────────────────┘
```

<br>

## Features

- 📡 **Dual-source acquisition** — pulls raw daily data from NOAA GHCN (`.dly` files) and NASA POWER (REST API)
- 🧹 **Robust preprocessing** — fixed-width `.dly` parsing, unit correction (tenths → real units), missing-value interpolation, graceful fallback when a data element is entirely absent
- 📊 **Full EDA** — station maps, correlation heatmaps, distribution/boxplots, time series by risk label
- 🔮 **30-day forecasting** — Prophet models for rainfall, wind speed, and temperature with confidence intervals
- 🧠 **Risk classification** — SVM (RBF kernel, class-balanced) trained on rule-based historical labels
- 📓 **Visual Colab notebook** — every stage renders tables/plots inline, from raw data to final 30-day risk timeline
- 💾 **Reproducible outputs** — cleaned datasets, trained model (`.pkl`), and forecasts saved to disk

<br>

## Tech Stack

<img src="https://skillicons.dev/icons?i=python,tensorflow,scikitlearn"/>

`Python` `Pandas` `NumPy` `Prophet` `Scikit-Learn (SVM)` `Matplotlib` `Requests`

**Data Sources:** [NASA POWER](https://power.larc.nasa.gov/) · [NOAA GHCN Daily](https://www.ncei.noaa.gov/products/land-based-station/global-historical-climatology-network-daily)

<br>

## Project Structure

```text
weather-risk-prediction/
├── proyek_uas_ml_FIXED.py              # Full pipeline as a standalone script
├── Proyek_UAS_ML_FIXED_VISUAL.ipynb     # Same pipeline, cell-by-cell with visuals (recommended)
├── outputs/                             # Generated at runtime
│   ├── noaa_sumatera_daily_FIXED.csv
│   ├── nasa_power_sumatera_daily_FIXED.csv
│   ├── nasa_noaa_sumatera_daily_CLEAN_FIXED.csv
│   ├── dataset_label_abs_FINAL_FIXED.csv
│   ├── forecast_cuaca_30_hari_FIXED.csv
│   ├── prediksi_risiko_30_hari_FIXED.csv
│   ├── svm_FINAL_FIXED.pkl
│   └── scaler_FINAL_FIXED.pkl
└── README.md
```

<br>

## Getting Started

### Option 1 — Google Colab (recommended)

1. Open [`Proyek_UAS_ML_FIXED_VISUAL.ipynb`](./Proyek_UAS_ML_FIXED_VISUAL.ipynb) in Google Colab.
2. Run all cells (`Runtime → Run all`). The first cell installs `prophet` and mounts Google Drive.
3. Outputs (datasets, model, forecasts, plots) are saved automatically to your Drive.

### Option 2 — Local / script

```bash
pip install pandas numpy requests prophet scikit-learn joblib matplotlib
python proyek_uas_ml_FIXED.py
```

> Set `RUNNING_ON_COLAB = False` at the top of the script if running outside Colab.

<br>

## Risk Classification Rules

| Rain (mm/day) | Wind (m/s) | Temp (°C) | Risk Level |
|---|---|---|---|
| < 5 | < 5 | < 34 | 🟢 **AMAN** |
| 5–20 | 5–10 | ≥ 34 | 🟡 **WASPADA** |
| > 20 | > 10 | — | 🔴 **BAHAYA** |

> Thresholds are configurable in the `label_risk_absolute()` function and should be validated against local meteorological standards (e.g. BMKG) before operational use.

<br>

## 🔧 Data Quality Fixes Applied

The pipeline was audited and hardened against several data-integrity bugs found in the original implementation:

| Issue | Fix |
|---|---|
| NOAA `.dly` parsed with regex, misaligning values when the source flag was a digit | Replaced with spec-accurate **fixed-width slicing** |
| NOAA values used raw integers instead of the documented tenths scale | Values now divided by 10 for `PRCP`, `TMAX`, `TMIN`, `AWND` |
| NASA POWER data for 4 provinces silently collapsed to 1 province via `drop_duplicates('date')` | Replaced with a proper **mean aggregation across all provinces** |
| Multi-station NOAA aggregation used `.first()`, arbitrarily picking one station | Replaced with `.mean()` across stations |
| Missing elements (e.g. no station recording `AWND`) caused a `KeyError` | Column is now reindexed and filled with a safe fallback instead of crashing |

<br>

## Model Performance (example run)

- **Accuracy:** ~96% on held-out time-ordered test split
- **Class balance:** `class_weight='balanced'` used to offset the natural skew toward WASPADA days
- Full classification report, confusion matrix, and decision boundary visualization available in the notebook

<br>

## Roadmap

- [ ] Per-province forecasting & classification (currently pooled into one Sumatera-wide series)
- [ ] Cross-validation instead of a single train/test split
- [ ] Compare SVM against Random Forest / XGBoost baselines
- [ ] Deploy as a lightweight API for real-time risk lookups

<br>

## License

Released under the [MIT License](./LICENSE).

<br>

<p align="center">
  <sub>Built by Muhammad Almas Albirra Hamid · Informatics Engineering, Universitas Muhammadiyah Riau</sub>
</p>
