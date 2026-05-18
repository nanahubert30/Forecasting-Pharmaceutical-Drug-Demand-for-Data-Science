# Predictive Analytics Model for Forecasting Pharmaceutical Drug Demand Using Historical Sales Data

> **Research Paper** | XGBoost · Time-Series Forecasting · Pharmaceutical Inventory · Feature Engineering

---

## Abstract

Stockouts and expired inventory are two sides of the same broken planning process — both cost pharmacies money that could be avoided. This paper builds a **machine learning forecasting pipeline** trained on six years of hourly pharmaceutical sales data (~20,000 records across eight drug categories) to provide more reliable demand estimates than the static reorder rules most outlets still rely on.

Key outcomes:
- Removed **30,000+ corrupted rows** from raw data before modelling
- Engineered a **25-variable feature set** combining lag history, rolling statistics, and cyclic time encodings
- XGBoost achieved **MAE 1.628**, **RMSE 2.853**, **R² 0.42** — outperforming all linear baselines
- **24-hour lag** identified as the single most informative predictor by a wide margin
- Time-series cross-validation (5 folds) confirmed the improvement generalised across time windows

**Keywords:** Demand forecasting · Pharmaceutical sales · XGBoost · Time-series · Machine learning · Inventory management · Cyclic encoding

---

## Table of Contents

- [Introduction](#introduction)
- [Dataset & Preprocessing](#dataset--preprocessing)
- [Exploratory Data Analysis](#exploratory-data-analysis)
- [Methodology](#methodology)
- [Results & Discussion](#results--discussion)
- [Conclusion](#conclusion)
- [Tech Stack](#tech-stack)

---

## Introduction

Pharmaceutical inventory is an operational problem where being wrong in either direction is genuinely costly. Too much stock ties up capital and risks expiry losses. Too little causes stockouts — patients leave without medication and reputational damage follows.

Despite point-of-sale systems logging every transaction down to the hour, a large share of pharmacies — particularly independent outlets and mid-tier distributors — still manage replenishment through rules of thumb. **"Order when stock drops below X"** captures no seasonality, no day-of-week effect, and no sensitivity to trend shifts.

This study addresses that gap with a complete, practitioner-oriented forecasting pipeline using six years of real hourly transaction logs across eight drug categories.

---

## Dataset & Preprocessing

| Property | Value |
|----------|-------|
| Source system | Single point-of-sale outlet |
| Date range | 2 January 2014 – 9 December 2019 |
| Raw rows | 50,532 |
| Rows removed (corrupted) | 30,504 (`#VALUE!` Excel formula errors) |
| **Valid rows after cleaning** | **20,028** |
| Drug categories | 8 |
| Missing values after clean | 0 |
| Duplicate rows | 0 |

**Drug categories covered:**

| Abbreviation | Full Name | Therapeutic Class |
|---|---|---|
| AAD | Acetic Acid Derivatives | Analgesic |
| PAD | Propionic Acid Derivatives | Analgesic |
| SAD | Salicylic Acid Derivatives | Analgesic |
| P&A | Pyrazolones & Anilides | Analgesic |
| ANX | Anxiolytic Drugs | Anxiolytic/Sedative |
| H&S | Hypnotics & Sedatives | Anxiolytic/Sedative |
| OAD | Obstructive Airway Drugs | Respiratory |
| AHT | Antihistamines | Antihistamine |

---

## Exploratory Data Analysis

### 1. Sales Distribution per Category

**Fig. 1 — Non-Zero Hourly Sales Distributions (All Drug Categories)**

![Sales Distribution per Category](images/fig1_sales_distribution.png)

All eight categories show a **right-skewed distribution** with most active hours clustered in the 1–3 unit range and a long tail of higher-volume events. P&A stands out as both the highest-volume and widest-spread category (paracetamol-class drugs are among the most broadly dispensed medications). H&S sits at the opposite extreme — low median, narrow distribution — reflecting its prescription-controlled status.

---

### 2. Cumulative Volume & Market Share

**Fig. 2 — Total Sales Volume (Bar) and Market Share Breakdown (Pie)**

![Cumulative Volume and Market Share](images/fig2_cumulative_volume_market_share.png)

P&A alone accounts for a **disproportionate share** of total units over the six-year window (24,890 units). Analgesic subgroups (AAD, PAD, SAD) cluster in the middle tier; H&S and AHT occupy the lowest bands. High-volume categories have enough signal for useful predictions; low-volume categories present a different challenge entirely.

---

### 3. Monthly Trend & Annual Aggregates

**Fig. 3 — Monthly Aggregated Sales Across All Drug Categories (2014–2019)**

![Monthly Trend](images/fig3_monthly_trend.png)

A visible seasonal pattern: sales are generally **somewhat higher between October and February**, but the rhythm is a gentle pulse rather than a sharp winter spike. P&A sits above all other lines throughout the entire period.

**Fig. 4 — Annual Stacked Sales by Category (Left) and Total Annual Trend (Right)**

![Annual Sales](images/fig4_annual_sales.png)

Volumes were **broadly stable from 2014 to 2018**. 2019 appears lower only because the data ends in early December. No structural break in any year — the model does not need to learn a discontinuity.

---

### 4. Within-Month Seasonal Patterns

**Fig. 5 — Average Hourly Sales by Month for Each of the Eight Categories**

![Seasonal Patterns](images/fig5_seasonal_patterns.png)

Breaking seasonality down at individual drug level reveals critical differences:
- **AAD and OAD:** clearest winter uptick
- **ANX:** relatively flat monthly profile
- **P&A:** elevated year-round with only modest seasonal movement

Applying a single seasonal multiplier across all eight drugs would overcorrect flat-profile categories and undercorrect strongly seasonal ones — justifying the decision to train **individual models per drug**.

---

### 5. Day-of-Week Patterns

**Fig. 6 — Day-of-Week Demand Heatmap (Left) and Weekday vs. Weekend Comparison (Right)**

![Day-of-Week Heatmap](images/fig6_dayofweek_heatmap.png)

Most categories are stable across the working week. The most notable deviation: **ANX is noticeably higher on weekdays** than weekends — anxiolytic prescriptions are mostly collected after weekday GP consultations. This weekday premium is consistent enough to encode explicitly as `IsWeekend`.

---

### 6. Intraday Demand Profile

**Fig. 7 — Average Hourly Sales by Hour of Day (Left) and Hour × Day Heatmap (Right)**

![Intraday Profile](images/fig7_intraday_profile.png)

The most unambiguous pattern in the dataset:
- **Midnight → 7 AM:** essentially zero activity
- **8 AM:** sharp climb
- **Late morning → early afternoon:** broad plateau
- **~5 PM onwards:** gradual decline

This pattern is **consistent across every drug category and every day of the week**. Any model that cannot represent this intraday cycle will produce poor forecasts regardless of how well it handles everything else.

---

### 7. Correlation Between Categories

**Fig. 8 — Pearson Correlation Matrix for All Eight Drug Category Sales**

![Correlation Matrix](images/fig8_correlation_matrix.png)

Inter-category correlations are mostly modest:
- Highest: PAD ↔ P&A (~0.25), AAD ↔ P&A (~0.22) — within analgesic cluster
- ANX ↔ H&S (0.19) — consistent with co-prescription in anxiety-sleep comorbidity
- No values high enough to suggest severe multicollinearity problems

Weak inter-category correlations support **individual category models** over a purely aggregate approach.

---

### 8. Year-on-Year Distribution

**Fig. 9 — Year-on-Year Boxplots of Hourly Sales per Drug Category (Outliers Hidden)**

![Year-on-Year Boxplots](images/fig9_yearonyear_boxplots.png)

Median values stable across years for most drugs. P&A showed the widest and most variable IQR — highest demand and least predictable per hour. H&S remained tight and near-zero every year, confirming it is a genuinely low-volume, low-variance intermittent-demand category.

---

### 9. Time-of-Day Distribution (Violin Plots)

**Fig. 10 — Sales Distributions by Time-of-Day Segment Across All Drug Categories**

![Violin Plots](images/fig10_violin_plots.png)

Morning and Afternoon segments have **wide, diffuse shapes** — high median but also high variance. Night violins are narrow and concentrated near zero for every drug. This shows the **variance itself, not just the mean, is time-of-day dependent** — something the rolling standard deviation feature was specifically designed to capture.

---

### 10. 30-Day Rolling Average

**Fig. 11 — 30-Day Rolling Average of Daily Totals (Smoothed Trend)**

![Rolling Average](images/fig11_rolling_average.png)

The rolling window strips out intraday noise and makes the seasonal structure visible at scale. The mild winter uplift is clear across the full six-year run. Crucially, the series shows **no sudden level shifts or trend breaks** — the model trained through 2018 is not extrapolating into a completely different regime when forecasting 2019.

---

### 11. Weekday vs. Weekend

**Fig. 12 — Weekday vs. Weekend Average Hourly Sales Across All Eight Categories**

![Weekday vs Weekend](images/fig12_weekday_vs_weekend.png)

For most categories the weekday/weekend difference is under 15%. **ANX is the clear exception**: weekday demand runs ~33% above weekend levels (0.41 vs. 0.31 units/hour). This concrete difference justifies including `IsWeekend` as an explicit binary feature.

---

## Methodology

### Feature Engineering (25 Features)

**Fig. 13 — Cyclic Encoding Scatter Plots for Hour, Month, and Day-of-Week**

![Cyclic Encoding](images/fig13_cyclic_encoding.png)

Twenty-five features were constructed across four groups:

| Group | Features | Purpose |
|-------|----------|---------|
| **Calendar** | Year, Month, Date, Hour, DayOfWeek, WeekOfYear, Quarter, DayOfYear, IsWeekend, TimeOfDay | Base temporal signals |
| **Cyclic encodings** | sin/cos for Hour (period 24), Month (period 12), DayOfWeek (period 7) | Preserve circular continuity — avoids artificial cliff at period boundaries (Hour 23 ↔ Hour 0) |
| **Lag features** | TotalSales lagged 1, 2, 3, 6, 12, 24 hours | Explicit recent history; 24h lag is the single most informative feature |
| **Rolling statistics** | 6h rolling mean, 24h rolling mean, 24h rolling std (all shifted 1 period) | Short-horizon trend context; no data leakage |

The (sin, cos) pairs in Fig. 13 trace proper unit circles, confirming geometrically correct encoding.

### Train–Test Split

- **Chronological 80/20 split** (no shuffling)
- Training: January 2014 – August 2018 (16,003 records)
- Test: August 2018 – December 2019 (4,001 records)
- Random splits would leak future time-steps into training → inflated metrics

### Models Evaluated

| Model | Configuration |
|-------|--------------|
| **Linear Regression (OLS)** | StandardScaler-normalised features; simple baseline |
| **Ridge Regression** | α = 10; L2 regularisation to check for multicollinearity effects |
| **XGBoost Regressor** | 500 estimators, lr = 0.06, max_depth = 6, subsample = 0.80, λ = 1.5, α = 0.5; early stopping at round 83 |

**Evaluation metrics:** MAE (interpretable in units/hour), RMSE (penalises large errors), R² (variance explained)  
**Validation:** 5-fold time-series cross-validation (`TimeSeriesSplit`) — each fold's validation window sits strictly after its training window.

---

## Results & Discussion

### Overall Model Comparison

**Fig. 14 — MAE, RMSE, and R² Comparisons Across All Three Models**

![Model Comparison](images/fig14_model_comparison.png)

| Model | MAE | RMSE | R² |
|-------|-----|------|----|
| Linear Regression (OLS) | 1.9161 | 3.0658 | 0.3340 |
| Ridge Regression (α=10) | 1.9236 | 3.0660 | 0.3339 |
| **XGBoost Regressor** | **1.6279** | **2.8525** | **0.4235** |

XGBoost delivers a **~15% MAE reduction** over OLS and accounts for **9 additional percentage points** of variance. The near-identical OLS and Ridge scores confirm multicollinearity was not a problem — the XGBoost advantage comes from **capturing non-linear feature interactions**, not regularisation.

---

### XGBoost Training Behaviour

**Fig. 15 — Validation RMSE by Boosting Round; Early Stopping Fires at Round 83**

![XGBoost Training](images/fig15_xgboost_training.png)

The curve drops sharply in rounds 1–30 as the model locks onto the main demand signals, then settles into gradual improvement before early stopping triggers at round 83. No upward creep after the minimum — regularisation settings were appropriate and the model was not memorising training noise.

---

### Prediction Accuracy & Residuals

**Fig. 16 — Actual vs. Predicted: Time-Series Overlay (First 500 Hours) and Full-Set Scatter**

![Actual vs Predicted](images/fig16_actual_vs_predicted.png)

The model tracks the general demand shape well — the overnight quiet, the morning rise, the afternoon plateau. Where it **visibly undershoots is at the highest-demand spikes**, a known characteristic of gradient boosted regressors: leaf values are bounded by training data, so rare extreme events get underestimated. This is a data coverage limitation, not a modelling error.

**Fig. 17 — Residual Distribution and Residuals vs. Fitted Values**

![Residuals](images/fig17_residuals.png)

Residuals are centred near zero (mean = 0.041) with a roughly symmetric distribution. The slight widening spread at higher fitted values is consistent with spike underestimation, but there is no curved pattern that would signal a missing non-linear term.

---

### Feature Importance

**Fig. 18 — Feature Importances by XGBoost Gain Score (Ranked Ascending)**

![Feature Importance](images/fig18_feature_importance.png)

| Rank | Feature | Interpretation |
|------|---------|---------------|
| 🥇 1 | `TotalSales_lag1` | Last hour's sales — immediate autocorrelation |
| 🥈 2 | `TotalSales_lag24` | Same hour yesterday — strongest daily cycle signal |
| 3 | `Hour_cos` | Cyclic hour encoding outranks raw `Hour` integer |
| 4 | `IsWeekend` | Explicit weekday/weekend flag |
| 5 | `TimeOfDay_enc` | Coarse 4-part time segment |
| ... | Rolling means | Short-horizon trend context |
| Bottom | `Quarter`, `DayOfWeek`, `Month_sin` | Once lag+cyclic signals are present, raw calendar IDs add little |

> **Key practical insight:** The best guide to how busy 10 AM will be today is how busy 10 AM was yesterday. A stripped-down model using just the 24h lag and calendar signals would capture most of the gain.

---

### Per-Drug Performance

**Fig. 19 — Per-Drug MAE, RMSE, and R² Comparison Charts**

![Per-Drug Performance](images/fig19_perdrug_performance.png)

| Drug | MAE | RMSE | R² | Notes |
|------|-----|------|----|-------|
| AAD | 0.317 | 0.576 | 0.088 | |
| PAD | 0.230 | 0.397 | 0.074 | |
| SAD | 0.239 | 0.427 | 0.033 | |
| **P&A** | **1.113** | **2.046** | **0.242** | Best R² — highest volume, most signal |
| ANX | 0.509 | 0.888 | 0.099 | |
| **H&S** | 0.073 | 0.292 | **−0.069** | ⚠️ Model outperformed by flat mean — intermittent demand |
| OAD | 0.528 | 1.390 | 0.009 | |
| AHT | 0.228 | 0.419 | 0.095 | |

> **H&S warning:** Negative R² means a flat mean prediction beats the model on this drug. H&S has intermittent demand — tiny amounts, irregular intervals, no predictable hourly structure. A **two-stage model** (classify whether any sale occurs, then predict quantity conditionally) is the right approach for this category. Do not use a point-forecast model for H&S replenishment decisions.

---

### Time-Series Cross-Validation

**Fig. 20 — Time-Series Cross-Validation: R² (Left) and MAE (Right) Across Five Chronological Folds**

![Cross-Validation](images/fig20_crossvalidation.png)

| Metric | Mean | Std Dev |
|--------|------|---------|
| R² | **0.360** | ±0.035 |
| MAE | **1.790** | ±0.078 |

The spread is modest — no single fold diverged dramatically. Fold 5 (latest window, most training data) achieved the highest R² (0.416). **The model generalises** across time windows; the test-set results are not an artefact of the specific split.

---

## Conclusion

This paper delivered a complete end-to-end forecasting pipeline for pharmaceutical drug demand — from a messy, partially corrupted hourly sales file to a validated machine learning model that demonstrably outperforms linear baselines.

**Summary of answers to research questions:**

| RQ | Finding |
|----|---------|
| **RQ1: Demand patterns** | Pronounced intraday cycle + mild winter seasonality are universal; per-category differences in weekday/weekend ratio and seasonal amplitude are real and worth encoding separately |
| **RQ2: Feature improvement** | Engineered features produced 15% MAE reduction over OLS; most gain came from lag and rolling features rather than calendar encodings alone |
| **RQ3: Generalisation** | 5-fold time-series CV confirmed generalisation, mean R² = 0.36 across all folds |
| **RQ4: Feature ranking** | Lag features (especially 24h lag) dominated, followed by rolling means → cyclic encodings → raw calendar variables |

**Three directions for future work:**
1. Two-stage intermittent demand model for H&S and SAD (near-zero R² categories)
2. External covariates — local illness surveillance, public holiday calendars, weather signals
3. Live deployment trial with rolling monthly retraining to test real-world inventory cost reduction

---

## Practical Recommendations

| Decision | Recommendation |
|----------|---------------|
| **Daily replenishment trigger** | Build on 24h-ahead predictions; MAE in best categories is small enough that predicted values + modest safety buffer minimises stockouts without over-ordering |
| **Seasonal procurement** | Bake the autumn/winter uplift in as an explicit assumption multiplier; don't rely solely on the model's point estimate |
| **Low-volume drugs (H&S)** | Use a min-max rule governed by rolling mean, not a point forecast, until sufficient history accumulates for a reliable intermittent-demand model |

---

## Tech Stack

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python)
![XGBoost](https://img.shields.io/badge/XGBoost-Regressor-orange)
![scikit-learn](https://img.shields.io/badge/scikit--learn-TimeSeriesSplit-F7931E?logo=scikit-learn)
![pandas](https://img.shields.io/badge/pandas-Data%20Processing-150458?logo=pandas)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter)

| Component | Tool/Library | Purpose |
|-----------|-------------|---------|
| Data processing | pandas, NumPy | Cleaning, feature engineering |
| Modelling | XGBoost, scikit-learn | Regression, cross-validation |
| Visualisation | Matplotlib, Seaborn | EDA plots |
| Cyclic encoding | NumPy (sin/cos) | Periodic time features |
| Validation | `TimeSeriesSplit` | Chronological fold CV |
| Environment | Jupyter Notebook | Reproducibility (seed=42) |

---

## References

Key references: Box & Jenkins ARIMA (2015), Hyndman & Athanasopoulos (2021), Breiman Random Forests (2001), Chen & Guestrin XGBoost (2016), Turrini et al. drug demand forecasting with neural networks (2021), Priore et al. ML for consumption forecasting (2008). Full reference list available in the paper PDF.

---

*Dataset: Hourly pharmaceutical sales, single POS system, Jan 2014 – Dec 2019 | Random seed = 42 for all stochastic components*
