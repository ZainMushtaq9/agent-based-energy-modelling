# Agent-Based Energy Modelling: Household Power Load Forecasting

Hourly load forecasting for a single household, combining an agent-based simulation of household behaviour with gradient-boosted regression on four years of measured minute-level power readings.

## Honest result

**XGBoost test R2 = 0.4137 (RMSE 0.6395 kW, MAE 0.4355 kW)** on 6,827 held-out hours. That is a **weak** result: the model explains only 41% of the variance in hourly load. It clearly beats the baselines — persistence (lag-1) R2 0.0916 and the mean baseline R2 -0.0126 — and it beats Linear Regression (R2 0.3457), but 59% of the variance remains unexplained. This is a regression task; R2, RMSE and MAE are the metrics.

| Model | R2 | RMSE (kW) | MAE (kW) | CV R2 |
|---|---|---|---|---|
| **XGBoost** | **0.4137** | **0.6395** | **0.4355** | **0.4451** |
| LinearRegression | 0.3457 | 0.6756 | 0.4798 | — |
| Persistence (lag-1) | 0.0916 | 0.7960 | 0.5134 | — |
| Mean baseline | -0.0126 | 0.8405 | 0.6830 | — |

Cross-validation (3-fold TimeSeriesSplit on the training set): mean R2 0.4451 (folds 0.4045, 0.4623, 0.4684; std 0.0288). The train/test gap is only 0.0314, so the model generalises as well as it trains — the verdict is **ceiling-limited**: calendar plus lag features cap out in the low 0.40s on this series because individual appliance switch-ons cannot be foreseen from them. About 1 in 10 test hours is missed by more than 1 kW, and errors are largest in the evening peak (19:00 MAE 0.782 kW).

The agent-based simulation (200 household agents, 30 days, hourly) reproduces the two-peak daily shape only in part: normalised profile correlation 0.6646 with the real profile, MAPE 34.46%. It peaks two hours early (19:00 vs the real 21:00) and misses the real load's sustained daytime plateau. The simulation is synthetic output and is labelled as such wherever it appears.

## Final prediction demo

The best model forecasts the first 3 held-out test hours:

| Hour | Predicted (kW) | Actual (kW) | Error (kW) |
|---|---|---|---|
| 1 | 2.189 | 1.450 | 0.739 |
| 2 | 1.477 | 1.648 | 0.171 |
| 3 | 1.682 | 1.423 | 0.259 |

Mean absolute error on these 3 hours: **0.39 kW** — close to the full-test MAE of 0.4355 kW, so the demo is representative.

## What is in this repo

- `57-agent-based-energy-modelling-github.ipynb` — the full notebook: 32 code cells, 0 markdown cells, fully executed with stored outputs. EDA, cleaning, hourly resampling, the 200-agent simulation, feature engineering, baselines, XGBoost vs Linear Regression, TimeSeriesSplit validation, residual analysis and the final 3-hour prediction demo.
- `REPORT.md` — the full report: gap, innovation, methodology, dataset, results with tables and graphs, validation (including the weak-R2 discussion), prediction demo, future plan, references, reproducibility.
- `figures/` — 9 PNGs from the notebook's stored outputs.
- `household_power_subsample.csv` — the dataset the notebook reads from its own folder: 51,882 minute-level readings from one household in France, Dec 2006 – Nov 2010 (every 40th minute of the full 2,075,259 readings). 649 rows with missing measurements were dropped, leaving 51,233 clean rows. (Not part of this upload set — place it beside the notebook to run it.)

## Figures

Real mean hourly load profile — evening peak at 21:00 (1.900 kW), night low at 03:00 (0.442 kW):

![Real mean hourly load profile](figures/fig01_hourly_load_profile.png)

Load distribution — median 0.604 kW, 99th percentile 4.876 kW:

![Distribution of minute-level active power](figures/fig02_load_distribution.png)

Correlation heatmap — global intensity correlates 0.999 with active power:

![Correlation between all measurements](figures/fig03_correlation_heatmap.png)

Mean load by month — January 1.477 kW, August 0.567 kW:

![Mean load by month](figures/fig04_mean_load_by_month.png)

Simulated vs real daily profile — the simulation gets the two-peak shape roughly right but peaks early and misses the daytime plateau:

![Daily load profile: simulated vs real](figures/fig06_simulated_vs_real_profile.png)

Forecast vs actual, first 14 days of the test set — the forecast tracks the daily cycle but misses the sharp upward spikes:

![Forecast vs actual, first 14 days of the test set](figures/fig07_forecast_vs_actual.png)

Forecast residuals — near-zero mean (-0.0203 kW), std 0.6392 kW; 5.83% of hours under-predicted by more than 1 kW:

![Forecast residuals, test set](figures/fig08_residuals.png)

XGBoost feature importance — lag1 carries 0.4110 of the weight, hour 0.1859:

![XGBoost feature importance](figures/fig09_feature_importance.png)

## How to run

1. Place `household_power_subsample.csv` beside the notebook.
2. Python 3 with pandas, NumPy, matplotlib, seaborn, scikit-learn and XGBoost.
3. Run all cells top to bottom. The quality-gate cell prints the test R2, RMSE, MAE, CV R2, simulation profile correlation and MAPE, and the verdict; the last cell prints the 3-hour prediction demo.
