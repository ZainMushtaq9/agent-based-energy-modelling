# Agent-Based Energy Modelling — Household Agents + ML Load Forecasting
## Complete Report
**Notebook:** `agent-based-energy-modelling.ipynb` (40 code cells, 0 markdown cells, executed end-to-end, no errors)
**Date of this report:** 3 December 2026
**Seed used everywhere:** 42
**What this notebook does:** it works on a systematic subsample (every 40th minute, 51,882 readings) of a single household's minute-level electricity consumption from December 2006 to November 2010, builds a simple agent-based simulation of 200 household agents with morning/evening behaviour rules and compares its daily load shape with the real one, and trains an XGBoost forecaster for next-hour aggregate demand on the hourly series.
---
## 1. Dataset and model
| Item | Detail |
|---|---|
| Dataset used | Individual household electric power consumption — minute-level readings (global active/reactive power, voltage, intensity, three sub-metered circuits) from one household, Dec 2006 – Nov 2010 |
| Shipped subsample | Every 40th minute of the full 2,075,259 readings → **51,882 readings, 2.81 MB**, saved as `data/household_power_subsample.csv` |
| Agent-based model | 200 household agents, 30 simulated days at hourly resolution; each agent has a base load (lognormal), a morning peak (07:00), an evening peak (19:00) and a weekend boost; aggregate load is the sum over agents |
| Forecasting model | XGBoost regressor (`XGBRegressor`, n_estimators=300, max_depth=6, learning_rate=0.05) + linear regression comparison, on the hourly series with lag features |
| Forecasting target | Next-hour global active power (kW) |
| Forecasting features (7) | hour of day, day of week, month, is_weekend, lag-1h load, lag-24h load, rolling 24h mean load |
**What the code does (by cell number in the downloaded file):**
- **Cell 1:** imports, seed 42, output folders.
- **Cell 2:** loads the subsample — `data/household_power_subsample.csv`.
- **Cells 3–32:** EDA 1–30 (see §3).
- **Cell 33:** agent-based simulation: 200 agents, 30 days hourly.
- **Cell 34:** simulated vs real hourly profile comparison (correlation, MAPE, charts).
- **Cell 35:** ML prep: hourly series, lag features, chronological 80/20 split.
- **Cell 36:** XGBoost + linear regression training, persistence (lag-1) and mean baselines.
- **Cell 37:** test-set evaluation, forecast-vs-actual and residual charts.
- **Cell 38:** 3-fold time-series cross-validation of XGBoost on the training set.
- **Cell 39:** XGBoost feature importances.
- **Cell 40:** run summary saved to `outputs/models/run_summary.txt`.
### Agent rules (as implemented)
- Each agent draws a base load from LogNormal(log 0.4, 0.7) kW, a morning peak factor Uniform(0.5, 2.0), an evening peak factor Uniform(1.0, 3.5) and a weekend boost Uniform(0.0, 0.3).
- Load at hour h: `base * (1 + morning * exp(-(h-7)^2 / (2*1.5^2)) + evening * exp(-(h-19)^2 / (2*2^2))) * (1 + weekend_boost if weekend) * (1 + N(0, 0.05))`, floored at 0.02 kW.
- Aggregate load is the sum over the 200 agents; the comparison uses the per-household mean (aggregate / 200).
---
## 2. Dataset
| Item | Detail |
|---|---|
| Dataset | Individual household electric power consumption (one household, France) |
| Local copy in this repo | `data/household_power_subsample.csv` (51,882 rows, 2.81 MB) — every 40th minute of the full 2,075,259 readings |
| Rows | **51,882** |
| Columns | **9** — datetime + 7 measurements + derived columns added during EDA |
| Span | **16 Dec 2006 17:24 → 26 Nov 2010 20:44** (1,441 days) |
| Literal missing values (NaN) | **649 rows (1.25%)** missing in all 7 measurement columns at once (gaps in the meter record); 0 missing datetimes |
| Duplicated rows | 0; duplicated datetimes 0 |
| Hourly series for ML | 34,134 hourly means (after dropping missing hours), 80/20 chronological split → train **27,307**, test **6,827** |
| Mean load | **1.095 kW** overall; night (0–5) 0.52 kW, morning (6–11) 1.22 kW, afternoon (12–17) 1.08 kW, evening (18–23) 1.55 kW |
### Columns
datetime, global_active_power (kW), global_reactive_power (kW), voltage (V), global_intensity (A), sub_metering_1 (kitchen, Wh), sub_metering_2 (laundry, Wh), sub_metering_3 (water heater / air conditioner, Wh).
---
## 3. EDA summary — 30 cells
The notebook contains **exactly 30 EDA code cells**, each as a code cell only (no markdown heading — the notebook has 0 markdown cells). Each EDA code cell starts with a short `print("EDA N")` line so the numbering is visible from the code alone. Every cell produces a real output (table or chart). EDA cells 12–15, 17, 26–27 add derived time columns (hour, day of week, month, part of day, is_weekend) to the working copy only; they do not change the shipped data.
| # | EDA cell | What it shows | Key finding |
|---|---|---|---|
| 1 | Dataset shape, columns and data types | Shape, columns, dtypes | 51,882 rows × 9 columns |
| 2 | First 10 rows | `head(10)` | Real meter readings from Dec 2006 |
| 3 | Last 10 rows | `tail(10)` | Readings end Nov 2010 |
| 4 | Descriptive statistics | Numeric summary | Active power mean 1.09 kW, max 11.12 kW; voltage mean 240.8 V |
| 5 | Datetime range and coverage | Span, readings per year | 2007–2009 ~13,140 readings each; 2006 only 550 (starts 16 Dec) |
| 6 | Missing values | Literal NaNs per column | 649 rows missing in all measurement columns (1.25%) |
| 7 | Duplicates and unique values | Duplicates, unique counts | 0 duplicates; 0 duplicated datetimes |
| 8 | Global active power distribution | Histogram | Right-skewed, mean 1.09 kW, most readings under 2 kW |
| 9 | Voltage distribution | Histogram | Mean 240.8 V, range ~223–253 V |
| 10 | Global intensity distribution | Histogram | Mean 4.63 A |
| 11 | Sub-metering shares | Mean kW by circuit | Kitchen 6.1%, laundry 7.3%, heating/AC 35.4%, unmetered remainder 51.2% |
| 12 | Mean load by hour of day | Line chart + table | Two peaks: 08:00 (1.48 kW) and 21:00 (1.90 kW); trough 03:00 (0.44 kW) |
| 13 | Mean load by day of week | Bar chart | Weekend higher: Sat 1.24, Sun 1.23 vs Mon 1.00 kW |
| 14 | Mean load by month | Bar chart | Winter high (Jan 1.48, Dec 1.49 kW), summer low (Aug 0.57 kW) |
| 15 | Weekday vs weekend hourly profile | Two lines | Weekend load runs above weekday load at almost every hour |
| 16 | Correlation heatmap | Full correlation matrix | Active power vs intensity 0.999 (same quantity in different units) |
| 17 | Load by part of day | Boxplots | Evening 1.55 kW > morning 1.22 > afternoon 1.08 > night 0.52 kW |
| 18 | Peak hours | Top/bottom hours | Top: 21:00 (1.90), 20:00 (1.90), 19:00 (1.80); bottom: 03:00 (0.44) |
| 19 | Voltage vs active power | Scatter (2,000 sampled readings) | Correlation −0.40: voltage dips slightly when load is high |
| 20 | Sub-metering 1 distribution | Histogram | Kitchen circuit, mostly 0 with cooking spikes |
| 21 | Sub-metering 2 distribution | Histogram | Laundry circuit, mostly 0 with wash spikes |
| 22 | Sub-metering 3 distribution | Histogram | Heating/AC circuit, the largest sub-metered load |
| 23 | Global reactive power distribution | Histogram | Mean 0.11 kW |
| 24 | Autocorrelation of hourly load | Bar chart | Lag-1 0.59, lag-24 0.36, lag-168 (1 week) 0.38 — load is persistent but noisy |
| 25 | Rolling 24h mean, Jan–Mar 2008 | Line chart | Winter load with visible weekly rhythm |
| 26 | Annual mean load trend | Bar chart | 2007: 1.12, 2008: 1.07, 2009: 1.08, 2010: 1.06 kW — flat; 2006 (1.88 kW) covers only 16 winter days |
| 27 | Weekend vs weekday mean load | Bar chart | Weekend 1.23 kW vs weekday 1.04 kW |
| 28 | Load quantiles by hour | p10/median/p90 lines | p90 reaches ~3.5 kW at 20:00–21:00; the median stays under 1.5 kW all day |
| 29 | Correlation of each feature with active power, ranked | Ranked table + bar chart | Intensity +0.999, sub-metering 3 +0.64, sub-metering 1 +0.49, voltage −0.40 |
| 30 | Hourly profile summary table | Full profile table | Peak 21:00 (1.90 kW), trough 03:00 (0.44 kW) |
**Main EDA conclusions:** demand has a strong daily shape (morning peak ~08:00, evening peak ~20:00–21:00), a strong seasonal shape (winter ~2.6× summer), and a weekend lift (~19% above weekdays). Heating/AC is the biggest sub-metered circuit (35.4%). Load is persistent hour-to-hour (lag-1 autocorrelation 0.59) but noisy, which limits how well any forecaster can do from calendar and lag features alone.
---
## 4. Models
| Step | Settings |
|---|---|
| Agent-based model | 200 agents, 30 days hourly; base load LogNormal(log 0.4, 0.7); morning peak Uniform(0.5, 2.0) at 07:00 (σ 1.5h); evening peak Uniform(1.0, 3.5) at 19:00 (σ 2.0h); weekend boost Uniform(0.0, 0.3); 5% multiplicative noise; floor 0.02 kW |
| Forecasting features | hour, day of week, month, is_weekend, lag-1h, lag-24h, rolling 24h mean |
| Forecasting target | Hourly global active power (kW) |
| Train / test split | Chronological 80/20 on the hourly series → train 27,307, test 6,827 (test starts 17 Feb 2010) |
| Main model | `XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8)` |
| Comparison models | Linear regression on the same features; persistence (lag-1 value as the forecast); mean baseline |
---
## 5. Results
"Verified" is what this project measured by running the code.
### 5.1 Agent-based simulation vs real load shape (verified)
| Metric | Verified (this run) |
|---|---|
| Profile correlation (both profiles normalised to mean 1) | **0.6648** |
| MAPE on the normalised hourly profile | **34.40%** |
| Simulated per-household mean load | 0.832 kW vs real 1.095 kW (24% low) |
| Simulated peak hour | 19:00 (1.95× mean) vs real 21:00 (1.74× mean) |
Full table: `outputs/tables/abm_profile_comparison.csv`. Chart: `outputs/figures/abm_profile_comparison.png`.
**The ABM result is modest, stated plainly:** the simulation reproduces the two-peak daily shape (morning and evening) but misses the real load's sustained daytime plateau — the simulated load falls back to base by 09:00–10:00 (0.63–0.71× mean) while the real load stays at 1.05–1.15× mean through the whole day, and the simulated morning rise starts too early (05:00–06:00 already 0.91–1.20× mean vs real 0.41–0.69×). A 0.66 profile correlation with 34% MAPE is a partial match, not a validated digital twin. Fixing it would need a daytime base-activity term and a later, narrower morning peak — noted in Limitations.
### 5.2 ML forecasting (verified, test set n=6,827 hourly points, chronological split)
| Model | R² | RMSE (kW) | MAE (kW) |
|---|---|---|---|
| **XGBoost** | **0.4137** | **0.6395** | **0.4355** |
| Linear regression | 0.3457 | 0.6756 | 0.4798 |
| Persistence (lag-1) baseline | 0.0916 | 0.7960 | 0.5134 |
| Mean baseline | −0.0126 | 0.8405 | 0.6830 |
Full table: `outputs/tables/model_comparison.csv`.
**The verified headline: XGBoost explains 41% of the variance in next-hour load (R² 0.4137, RMSE 0.6395 kW on a mean load of ~1.1 kW), beating the persistence baseline (R² 0.0916) and the mean baseline (R² −0.0126).** It is a real improvement over both baselines but not a strong forecaster in absolute terms — hourly household load is spiky (EDA 28: p90 ≈ 3.5 kW at peak hours vs a median under 1.5 kW), and calendar + lag features cannot predict individual appliance switch-ons. The 41% is a verified measurement on 6,827 held-out hours, not a claim that demand is predictable.
---
## 6. Model validation
### 6.1 Time-series cross-validation (XGBoost, training set)
`TimeSeriesSplit(n_splits=3)` on the training set (n=27,307). Full table: `outputs/tables/cv_table.csv`.
| Fold | 1 | 2 | 3 |
|---|---|---|---|
| R² | 0.4045 | 0.4623 | 0.4684 |
**Mean R² 0.4451, std 0.0295.** The CV mean (0.4451) is close to the test R² (0.4137), so the test result is not a lucky period.
### 6.2 Forecast vs actual (test set, first 14 days)
Chart: `outputs/figures/forecast_vs_actual.png`. Full table: `outputs/tables/forecast_test.csv`. The forecast tracks the daily cycle but under-predicts the sharp evening spikes.
### 6.3 Forecast residuals (XGBoost, test set)
Chart: `outputs/figures/forecast_residuals.png`. Residuals (actual − forecast) are centred near zero with a long right tail — the model misses upward spikes far more than downward ones.
### 6.4 Feature importance (XGBoost, gain)
Full table: `outputs/tables/feature_importance.csv`.
Chart: `outputs/figures/feature_importance.png`.
| Rank | Feature | Importance |
|---|---|---|
| 1 | lag1 (previous hour load) | 0.4110 |
| 2 | hour of day | 0.1859 |
| 3 | is_weekend | 0.1150 |
| 4 | roll24 (rolling 24h mean) | 0.0861 |
| 5 | day of week | 0.0752 |
| 6 | lag24 | 0.0665 |
| 7 | month | 0.0604 |
The previous hour's load dominates, followed by the hour of day — the model is mostly persistence plus the daily cycle.
---
## 7. Graphs and tables
All files are generated by running the notebook. Figures are PNG (150 dpi); tables are CSV.
### Figures — `outputs/figures/` (27 files)
| File | Content |
|---|---|
| `eda06_missing_values.png` | Missing values per column (649 in every measurement column) |
| `eda08_active_power.png` | Global active power histogram |
| `eda09_voltage.png` | Voltage histogram |
| `eda10_intensity.png` | Global intensity histogram |
| `eda11_submetering.png` | Mean power by sub-metered circuit |
| `eda12_hourly_profile.png` | Mean load by hour of day |
| `eda13_dow_profile.png` | Mean load by day of week |
| `eda14_monthly_profile.png` | Mean load by month |
| `eda15_weekday_weekend.png` | Hourly profile: weekday vs weekend |
| `eda16_correlation_heatmap.png` | Correlation heatmap |
| `eda17_part_of_day.png` | Load by part of day (boxplot) |
| `eda19_voltage_vs_power.png` | Voltage vs active power scatter |
| `eda20_sub1.png` | Sub-metering 1 histogram |
| `eda21_sub2.png` | Sub-metering 2 histogram |
| `eda22_sub3.png` | Sub-metering 3 histogram |
| `eda23_reactive_power.png` | Global reactive power histogram |
| `eda24_autocorr.png` | Autocorrelation of hourly load |
| `eda25_load_jan_mar_2008.png` | Hourly load, Jan–Mar 2008 |
| `eda26_annual_trend.png` | Mean load by year |
| `eda27_weekend_mean.png` | Weekday vs weekend mean load |
| `eda28_hourly_quantiles.png` | Load quantiles by hour of day |
| `eda29_feature_target_corr.png` | Ranked correlation of each feature with load |
| `abm_profile_comparison.png` | Hourly load shape: ABM vs real (normalised) |
| `abm_simulated_week.png` | Simulated aggregate load, first week |
| `forecast_vs_actual.png` | Forecast vs actual, first 14 test days |
| `forecast_residuals.png` | XGBoost forecast residuals (test set) |
| `feature_importance.png` | XGBoost feature importance |
### Tables — `outputs/tables/` (26 files)
| File | Content |
|---|---|
| `dataset_summary.csv` | Descriptive statistics |
| `dataset_dtypes.csv` | Column data types |
| `missing_zero_counts.csv` | Literal NaNs per column |
| `unique_counts.csv` | Unique values per column |
| `correlation_matrix.csv` | Full correlation matrix |
| `eda02_head10.csv` | First 10 rows |
| `eda03_tail10.csv` | Last 10 rows |
| `eda05_by_year.csv` | Readings per year |
| `eda11_submetering_shares.csv` | Mean kW and share by sub-metered circuit |
| `eda12_hourly_profile.csv` | Mean/std/count of load by hour |
| `eda13_dow_profile.csv` | Mean load by day of week |
| `eda14_monthly_profile.csv` | Mean load by month |
| `eda15_weekday_weekend.csv` | Hourly profile: weekday vs weekend |
| `eda17_part_of_day.csv` | Load stats by part of day |
| `eda18_peak_hours.csv` | Top 5 hours by mean load |
| `eda24_autocorr.csv` | Autocorrelation at lags 1–168h |
| `eda26_annual_trend.csv` | Mean load by year |
| `eda27_weekend_mean.csv` | Weekday vs weekend mean load |
| `eda28_hourly_quantiles.csv` | Load quantiles by hour |
| `eda29_feature_target_corr.csv` | Ranked correlation of each feature with load |
| `eda30_hourly_profile.csv` | Hourly profile summary table |
| `abm_profile_comparison.csv` | Real vs simulated hourly profile |
| `model_comparison.csv` | R², RMSE, MAE — all forecasting models |
| `cv_table.csv` | Time-series CV R² per fold (training set) |
| `feature_importance.csv` | XGBoost feature importances |
| `forecast_test.csv` | Actual vs forecast on the test set |
### Other files in this folder
| File | Content |
|---|---|
| `agent-based-energy-modelling.ipynb` | **The notebook** — 40 code cells, 0 markdown cells, executed, no errors |
| `data/household_power_subsample.csv` | The dataset subsample (51,882 rows) |
| `REPORT.md` | This report |
| `README.md` | Short README with how to run and the results table |
---
## 8. Limitations
1. **The ABM is a partial match, not a validated twin.** Profile correlation 0.66, MAPE 34.4%, and the simulated mean load is 24% low. The rules miss the daytime plateau and start the morning rise too early. It demonstrates the method; it does not reproduce this household.
2. **One household only.** All results describe a single household over 2006–2010. Nothing here generalises to other households, regions or years.
3. **Forecasting is modest (R² 0.41).** Hourly load is spiky and driven by individual appliance use that calendar and lag features cannot see. The forecaster tracks the daily cycle and misses the spikes.
4. **Systematic subsample.** Every 40th minute gives 51,882 readings, but the 40-minute spacing lands unevenly across hours (odd hours ~1,420 readings, even hours ~2,850) — every hour still has 1,400+ readings, so hourly means are stable, but minute-level detail is gone.
5. **Missing meter gaps.** 649 readings (1.25%) are missing in all measurement columns at once; the hourly series drops hours with no readings, so some weeks have gaps.
6. **No weather or occupancy data.** Temperature would explain much of the winter/summer swing (EDA 14), but no weather column exists in the data, so the models cannot use it.
7. **Sub-metering units.** Sub-metering values are Wh per 1-minute interval; the shares in EDA 11 convert them to mean kW (×60/1000). The "unmetered remainder" (51.2%) includes the fridge, lighting, electronics and everything else not on the three circuits.
8. **Not an energy-planning tool.** This is a learning / portfolio notebook. It must not be used to size equipment, plan grid capacity or make energy decisions.
---
## 9. How to run
```bash
# 1. Go to this folder
cd 57-agent-based-energy-modelling
# 2. Use the project Python environment (pandas, matplotlib, seaborn, scikit-learn, xgboost)
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
agent-based-energy-modelling.ipynb \
--output agent-based-energy-modelling.ipynb \
--ExecutePreprocessor.timeout=1200
```
The notebook reads `data/household_power_subsample.csv` (shipped in this folder). Running it regenerates all files under `outputs/figures/` and `outputs/tables/`. Runtime is a few minutes.
---
