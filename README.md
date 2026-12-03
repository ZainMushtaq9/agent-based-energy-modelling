# Agent-Based Energy Modelling — Household Agents + ML Load Forecasting
An ML notebook, with a full 30-cell EDA,
a simple agent-based simulation of 200 household agents with morning/evening
behaviour rules, and an XGBoost forecaster for next-hour aggregate demand.
- **Dataset:** Individual household electric power consumption — minute-level readings from one household, Dec 2006 – Nov 2010; shipped as a systematic subsample (every 40th minute, 51,882 readings)
- **Notebook:** `agent-based-energy-modelling.ipynb` (40 code cells, 0 markdown cells, executed, no errors)
- **Full report:** `REPORT.md`
## Results (verified)
**Agent-based simulation vs real load shape:** profile correlation **0.6648**, MAPE **34.40%** on the normalised hourly profile; simulated per-household mean load 0.832 kW vs real 1.095 kW. The simulation reproduces the two-peak daily shape but misses the sustained daytime plateau — a partial match, stated plainly in `REPORT.md` §5.
**ML forecasting (verified, test set n=6,827 hourly points, chronological split):**
| Model | R² | RMSE (kW) | MAE (kW) |
|---|---|---|---|
| **XGBoost** | **0.4137** | **0.6395** | **0.4355** |
| Linear regression | 0.3457 | 0.6756 | 0.4798 |
| Persistence (lag-1) baseline | 0.0916 | 0.7960 | 0.5134 |
| Mean baseline | −0.0126 | 0.8405 | 0.6830 |
3-fold time-series CV (XGBoost, training set): mean R² **0.4451**, fold scores 0.4045, 0.4623, 0.4684. Top feature: lag-1 load (importance 0.4110), then hour of day (0.1859).
Daily shape: peaks 08:00 (1.48 kW) and 21:00 (1.90 kW), trough 03:00 (0.44 kW); winter ~2.6× summer load; weekend 1.23 kW vs weekday 1.04 kW. Heating/AC is the biggest sub-metered circuit (35.4% of mean load).
## Graphs
![Mean load by hour](outputs/figures/eda12_hourly_profile.png)
![ABM vs real profile](outputs/figures/abm_profile_comparison.png)
![Simulated week](outputs/figures/abm_simulated_week.png)
![Forecast vs actual](outputs/figures/forecast_vs_actual.png)
![Feature importance](outputs/figures/feature_importance.png)
## What's inside
- `agent-based-energy-modelling.ipynb` — clean notebook: 40 code cells only (0 markdown cells), 30 EDA code cells (EDA 1–EDA 30),
agent-based simulation of 200 household agents, XGBoost + linear regression forecasting, time-series CV, forecast charts
- `data/household_power_subsample.csv` — dataset subsample (51,882 rows)
- `outputs/figures/` — 27 PNG charts
- `outputs/tables/` — 26 CSV tables (model comparison, CV, ABM profile comparison, forecast, …)
## How to run
```bash
cd 57-agent-based-energy-modelling
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
agent-based-energy-modelling.ipynb \
--output agent-based-energy-modelling.ipynb \
--ExecutePreprocessor.timeout=1200
```
Runs in a few minutes and regenerates `outputs/figures/` and `outputs/tables/`.
