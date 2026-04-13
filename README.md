# Mexico-s-exports-econometric-analysis
Econometric analysis of Mexico's export determinants across 32 states using OLS regression, EDA, and diagnostic tests on 2022 INEGI data.
# Mexico Exports — Econometric Analysis & Predictive Modeling

## Overview
Econometric analysis of Mexico's export determinants across 32 states using 2022 cross-sectional data from INEGI. Applies EDA, Multiple Linear Regression (OLS), and diagnostic tests to identify the structural and geographic factors that drive export performance at the state level.

## Business Problem
What are the main determinants of Mexico's export performance? Which structural and geographic variables increase or decrease export capacity across states?

## Key Questions Explored
1. Which regions concentrate the greatest export capacity — and which show untapped potential?
2. Which regions are over/under-performing relative to their structural characteristics?
3. Does productive diversification (lq_secondary) strengthen exports beyond geographic factors?
4. Does GDP per capita reflect export capacity or domestic consumption?

## Hypotheses
- **H1:** Regions with higher secondary sector specialization will exhibit stronger export capacity.
- **H2:** GDP per capita acts more as a proxy for domestic consumption than export capacity.
- **H3:** South and Centro-Sur-Oriente are underperforming relative to their structural characteristics.
- **H4:** Regions with higher FDI inflows will achieve faster export growth over time.

## Dataset
- **Source:** INEGI — Mexico's National Institute of Statistics and Geography (2022)
- **Scope:** 32 Mexican states · Cross-sectional data · 9 variables

## Variables
| Variable | Description |
|---|---|
| exports_2022 | **Dependent variable** — total exports per state |
| fdi_2022 | Foreign Direct Investment |
| gdp_per_capita_2018 | State-level GDP per capita |
| lq_primary | Location Quotient — primary sector specialization |
| lq_secondary | Location Quotient — manufacturing specialization |
| border_economic_activity | Economic interaction with U.S. border |
| border_distance | Distance to U.S. border (km) |
| region | Geographic region |

## Methodology
1. **EDA** — Descriptive statistics, histograms, boxplots by region
2. **Correlation Matrix & Scatterplots** — Linear relationships with exports
3. **Regional Analysis** — Export share, HHI concentration, residual gap analysis
4. **OLS Regression** — Baseline, extended, and log-transformed models
5. **Diagnostic Tests** — VIF (multicollinearity), Breusch-Pagan (heteroscedasticity), Jarque-Bera (normality)

## Key Findings
- **Border distance** shows the strongest negative correlation with exports (-0.74)
- **lq_secondary** shows the strongest positive correlation with exports (+0.70)
- Northeast and Northwest account for 60%+ of Mexico's total exports
- South outperforms expectations (+37% residual) due to natural resource specialization
- Mexico City significantly underperforms (-386%) as its economy is services-driven

## Model Results
| Model | Adj. R² | Notes |
|---|---|---|
| Baseline (lq_secondary + border_distance) | — | 2 variables |
| Extended (+ fdi + gdp_per_capita) | — | 4 variables |
| Log Transformation | — | Addresses skewness in exports |

## Tech Stack
Python · Pandas · NumPy · Statsmodels · Scikit-learn · Seaborn · Matplotlib

## Files
- `mexico_exports_econometric_analysis.py` — Clean Python script
- `mexico-exports-econometric-analysis.ipynb` — Original Jupyter notebook

## Author
Regina Romero de León · Business Intelligence Student · Tec de Monterrey

