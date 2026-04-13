"""
=============================================================================
Mexico Exports — Econometric Analysis & Predictive Modeling
=============================================================================
Project:    Academic Assignment — Econometrics & Business Intelligence
Author:     Regina Romero de León
Year:       2025

Description:
    Econometric analysis of Mexico's export determinants across 32 states
    using 2022 cross-sectional data from INEGI. Applies Exploratory Data
    Analysis (EDA), Multiple Linear Regression (OLS), and diagnostic tests
    to identify the structural and geographic factors that drive export
    performance at the state level.

Key Questions:
    - Which regions concentrate the greatest export capacity?
    - Does productive diversification strengthen exports beyond geography?
    - Does GDP per capita reflect export capacity or domestic consumption?
    - Which regions are over/under-performing relative to their structure?

Methodology:
    - Exploratory Data Analysis (EDA)
    - Descriptive Statistics & Data Visualization
    - Correlation Matrix & Scatterplots
    - OLS Multiple Linear Regression (baseline, extended, log/polynomial)
    - Residual Analysis & Regional Performance Gap
    - Diagnostic Tests: VIF, Breusch-Pagan, Jarque-Bera

Dataset:
    INEGI — Mexico National Institute of Statistics and Geography (2022)
    Custom database combining state-level variables for 32 federal entities.

Tools: Python · Pandas · NumPy · Statsmodels · Scikit-learn · Seaborn · Matplotlib
=============================================================================
"""

# =============================================================================
# 1. IMPORTS
# =============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.formula.api as smf
import statsmodels.api as sm
from sklearn import metrics
from statsmodels.stats.outliers_influence import variance_inflation_factor
from IPython.display import display
%matplotlib inline

# =============================================================================
# 2. LOAD DATA
# =============================================================================

# Load the custom INEGI dataset (32 Mexican states, 2022)
data = pd.read_excel('tarea_1_econometria.xlsx')
data.head()

# =============================================================================
# 3. VARIABLE OVERVIEW
# =============================================================================

# Variables and their justification:
# - state:                   Federal entity identifier
# - region:                  Geographic region (affects trade access & infrastructure)
# - exports_2022:            DEPENDENT VARIABLE — total exports per state (2022)
# - fdi_2022:                Foreign Direct Investment — stimulates production & exports
# - gdp_per_capita_2018:     Economic development proxy — may reflect domestic consumption
# - lq_primary:              Location Quotient (primary sector) — primary specialization
# - lq_secondary:            Location Quotient (secondary sector) — manufacturing specialization
# - border_economic_activity: Economic interaction with the U.S. border
# - border_distance:         Proximity to U.S. border — affects logistics costs

# =============================================================================
# 4. EXPLORATORY DATA ANALYSIS (EDA)
# =============================================================================

# --- 4.1 Dataset Shape & Structure ---
print("Shape:", data.shape)
print("\nColumns:", data.columns.tolist())
print("\nUnique values per column:\n", data.nunique())
print("\nMissing values:\n", data.isnull().sum())

# --- 4.2 Descriptive Statistics ---
desc_vars = [
    "exports_2022", "fdi_2022", "lq_primary",
    "lq_secondary", "border_economic_activity",
    "border_distance", "gdp_per_capita_2018"
]
print("\nDescriptive Statistics:")
display(data[desc_vars].describe())

# =============================================================================
# 5. DATA VISUALIZATION
# =============================================================================

# --- 5.1 Histograms — Distribution of Key Variables ---
variables_hist = [
    "exports_2022", "fdi_2022", "lq_secondary",
    "border_distance", "gdp_per_capita_2018"
]

sns.set(style="whitegrid")
plt.figure(figsize=(15, 10))

for i, var in enumerate(variables_hist, 1):
    plt.subplot(2, 3, i)
    sns.histplot(data[var], kde=True, color='skyblue', bins=15)
    plt.title(f'Distribution of {var}')
    plt.xlabel(var)
    plt.ylabel('Frequency')

plt.tight_layout()
plt.show()

# --- 5.2 Boxplots by Region ---
variables_box = [
    'exports_2022', 'border_economic_activity',
    'lq_secondary', 'border_distance'
]
region_col = 'region'

sns.set(style="whitegrid")
plt.figure(figsize=(15, 10))

for i, var in enumerate(variables_box, 1):
    plt.subplot(2, 2, i)
    sns.boxplot(x=region_col, y=var, data=data, palette="Set2")
    plt.title(f'{var} by Region')
    plt.xticks(rotation=45)
    plt.ylabel(var)

    # Add mean markers
    means = data.groupby(region_col)[var].mean()
    for j, region in enumerate(means.index):
        plt.scatter(j, means[region], color='red', marker='D',
                    s=50, label='Mean' if j == 0 else "")
    if i == 1:
        plt.legend()

plt.tight_layout()
plt.show()

# Regional dispersion metrics (IQR)
dispersion = data.groupby(region_col)[variables_box].agg(
    ['mean', 'std', lambda x: x.quantile(0.75) - x.quantile(0.25)]
)
dispersion.columns = ['_'.join(col).strip() for col in dispersion.columns.values]
print("\nRegional Dispersion Metrics (Mean, Standard Deviation, IQR):")
display(dispersion)

# --- 5.3 Correlation Matrix ---
corr_matrix = data[desc_vars].corr()

plt.figure(figsize=(8, 6))
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Correlation Matrix of Variables')
plt.show()

# --- 5.4 Scatterplots — Exports vs. Explanatory Variables ---
y_var = 'exports_2022'
vars_plot = [
    'fdi_2022', 'lq_primary', 'lq_secondary',
    'border_economic_activity', 'border_distance', 'gdp_per_capita_2018'
]

fig, axes = plt.subplots(3, 2, figsize=(12, 12))

for ax, v in zip(axes.flatten(), vars_plot):
    sns.regplot(data=data, x=v, y=y_var, ci=None, ax=ax,
                scatter_kws={'s': 30})
    r = data[[y_var, v]].corr().iloc[0, 1]
    ax.set_title(f'{y_var} vs {v} (r = {r:.2f})')

plt.tight_layout()
plt.show()

# Correlations with exports_2022 ranked by absolute value
corr_y = (data[[y_var] + vars_plot]
          .corr()[y_var]
          .drop(y_var)
          .sort_values(key=lambda s: s.abs(), ascending=False))
print('Correlations with exports_2022 (ranked by |r|):\n', corr_y)

# =============================================================================
# 6. KEY QUESTION 1 — REGIONAL EXPORT CONCENTRATION
# =============================================================================

# Which regions concentrate the greatest export capacity?
reg = (data.groupby('region', as_index=False)
           .agg(exports_2022=('exports_2022', 'sum'),
                fdi_2022=('fdi_2022', 'sum'),
                n_states=('state', 'count')))
reg['export_share_%'] = 100 * reg['exports_2022'] / reg['exports_2022'].sum()
reg = reg.sort_values('export_share_%', ascending=False).reset_index(drop=True)

# Herfindahl-Hirschman Index (HHI) — within-region export concentration
def hhi(x):
    s = x / x.sum()
    return (s ** 2).sum()

hhi_by_region = (data.groupby('region')['exports_2022']
                 .apply(hhi)
                 .rename('hhi_within_region')
                 .reset_index())
reg = reg.merge(hhi_by_region, on='region', how='left')

print("Regional export shares and within-region concentration (HHI):")
display(reg)

plt.figure(figsize=(8, 5))
plt.bar(reg['region'], reg['export_share_%'])
plt.title("Export share by region (%)")
plt.ylabel("% of total exports")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# =============================================================================
# 7. KEY QUESTION 2 — REGIONAL OVER/UNDER-PERFORMANCE (OLS RESIDUALS)
# =============================================================================

# Which regions are over/under-performing relative to structural characteristics?
model_df = data[['exports_2022', 'border_distance', 'lq_secondary',
                  'gdp_per_capita_2018', 'fdi_2022', 'region', 'state']].dropna()

X = sm.add_constant(model_df[['border_distance', 'lq_secondary',
                               'gdp_per_capita_2018', 'fdi_2022']])
y = model_df['exports_2022']

ols = sm.OLS(y, X).fit()
print(ols.summary())

model_df['residual'] = y - ols.predict(X)

res_region = (model_df.groupby('region', as_index=False)
              .agg(residual_sum=('residual', 'sum'),
                   residual_mean=('residual', 'mean'),
                   exports_2022=('exports_2022', 'sum')))
res_region['residual_%_of_exports'] = (
    100 * res_region['residual_sum'] / res_region['exports_2022']
)
res_region = res_region.sort_values('residual_%_of_exports')

print("Regional residuals (negative = untapped potential):")
display(res_region)

# =============================================================================
# 8. KEY QUESTION 3 — PRODUCTIVE DIVERSIFICATION VS. GEOGRAPHY
# =============================================================================

# Does lq_secondary strengthen exports beyond geographic factors?
X = data[["border_distance", "gdp_per_capita_2018", "fdi_2022",
           "lq_primary", "lq_secondary"]]
y = data["exports_2022"]
X = sm.add_constant(X)

model = sm.OLS(y, X).fit()
print(model.summary())

importance = model.params.abs().sort_values(ascending=False)
print("\nRanking of structural factor importance:")
print(importance)

# =============================================================================
# 9. KEY QUESTION 4 — GDP PER CAPITA: EXPORT CAPACITY OR DOMESTIC CONSUMPTION?
# =============================================================================

# Test non-linear (quadratic) relationship between GDP per capita and exports
data['gdppc2'] = data['gdp_per_capita_2018'] ** 2

X = data[['border_distance', 'fdi_2022', 'gdp_per_capita_2018',
           'gdppc2', "lq_primary", "lq_secondary"]]
X = sm.add_constant(X)
y = data['exports_2022']

model_gdp = sm.OLS(y, X).fit()
print(model_gdp.summary())

# =============================================================================
# 10. HYPOTHESES
# =============================================================================

# H1: Regions with higher secondary sector specialization (lq_secondary)
#     will exhibit stronger export capacity than less diversified regions.
#
# H2: GDP per capita does not fully capture export performance —
#     it may act more as a proxy for domestic consumption.
#
# H3: Some regions (South, Centro-Sur-Oriente) are underperforming
#     relative to their structural characteristics, suggesting untapped
#     export potential with greater investment and infrastructure.
#
# H4: Regions with higher FDI inflows will achieve faster export growth
#     over time compared to regions with lower FDI.

# =============================================================================
# 11. MULTIPLE LINEAR REGRESSION MODELS
# =============================================================================

# --- Model A: Baseline (1 explanatory + 1 control variable) ---
X_a = sm.add_constant(data[['lq_secondary', 'border_distance']])
y_a = data['exports_2022']
model_a = sm.OLS(y_a, X_a).fit()
print("\n--- Model A: Baseline ---")
print(model_a.summary())

# --- Model B: Extended (main variable + 2-4 controls) ---
X_b = sm.add_constant(data[['lq_secondary', 'border_distance',
                              'fdi_2022', 'gdp_per_capita_2018']])
model_b = sm.OLS(y_a, X_b).fit()
print("\n--- Model B: Extended ---")
print(model_b.summary())

# --- Model C: Log transformation to handle skewness ---
data['log_exports'] = np.log1p(data['exports_2022'])
data['log_fdi'] = np.log1p(data['fdi_2022'])

X_c = sm.add_constant(data[['lq_secondary', 'border_distance',
                              'log_fdi', 'gdp_per_capita_2018']])
y_c = data['log_exports']
model_c = sm.OLS(y_c, X_c).fit()
print("\n--- Model C: Log Transformation ---")
print(model_c.summary())

# =============================================================================
# 12. MODEL COMPARISON — Adjusted R² and RMSE
# =============================================================================

def rmse(actual, predicted):
    return np.sqrt(metrics.mean_squared_error(actual, predicted))

results = {
    'Model A (Baseline)': {
        'Adj. R²': model_a.rsquared_adj,
        'RMSE': rmse(y_a, model_a.fittedvalues)
    },
    'Model B (Extended)': {
        'Adj. R²': model_b.rsquared_adj,
        'RMSE': rmse(y_a, model_b.fittedvalues)
    },
    'Model C (Log)': {
        'Adj. R²': model_c.rsquared_adj,
        'RMSE': rmse(y_c, model_c.fittedvalues)
    }
}

print("\nModel Comparison:")
display(pd.DataFrame(results).T)

# =============================================================================
# 13. DIAGNOSTIC TESTS
# =============================================================================

# --- 13.1 Multicollinearity — Variance Inflation Factor (VIF) ---
X_vif = data[['lq_secondary', 'border_distance', 'fdi_2022', 'gdp_per_capita_2018']].dropna()
vif_data = pd.DataFrame()
vif_data["Variable"] = X_vif.columns
vif_data["VIF"] = [variance_inflation_factor(X_vif.values, i)
                   for i in range(X_vif.shape[1])]
print("\nVariance Inflation Factor (VIF):")
display(vif_data)

# --- 13.2 Heteroscedasticity — Breusch-Pagan Test ---
from statsmodels.stats.diagnostic import het_breuschpagan

bp_test = het_breuschpagan(model_b.resid, model_b.model.exog)
print("\nBreusch-Pagan Test:")
print(f"  LM Statistic: {bp_test[0]:.4f}")
print(f"  p-value:      {bp_test[1]:.4f}")
print("  Conclusion:", "Heteroscedasticity detected" if bp_test[1] < 0.05
      else "No heteroscedasticity detected")

# --- 13.3 Normality of Residuals — Jarque-Bera Test ---
from scipy.stats import jarque_bera

jb_stat, jb_p = jarque_bera(model_b.resid)
print("\nJarque-Bera Test:")
print(f"  JB Statistic: {jb_stat:.4f}")
print(f"  p-value:      {jb_p:.4f}")
print("  Conclusion:", "Residuals are NOT normally distributed" if jb_p < 0.05
      else "Residuals follow a normal distribution")
