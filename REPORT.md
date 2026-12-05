# Agent-Based Energy Modelling: Household Power Load Forecasting

## 1. Title

**Agent-Based Energy Modelling: Household Power Load Forecasting**

Hourly load forecasting for a single household, combining an agent-based simulation of household behaviour with gradient-boosted regression on four years of measured minute-level power readings.

## 2. Abstract

This project forecasts the next hour's household electricity load (global active power, kW) from calendar and lag features, and tests whether a small agent-based simulation of household behaviour reproduces the real daily load shape.

The measured data are 51,882 minute-level readings from one household in France, 16 December 2006 to 26 November 2010 (every 40th minute of the full 2,075,259 readings). After cleaning, the readings were resampled to 34,158 hourly loads. Two models were trained on a chronological 80/20 split (27,307 train hours, 6,827 test hours): XGBoost and Linear Regression, scored against a lag-1 persistence baseline and a mean baseline.

**Honest headline result: XGBoost test R2 = 0.4137 (RMSE 0.6395 kW, MAE 0.4355 kW).** That is a weak result — the model explains only 41% of the variance in hourly load. It clearly beats the persistence baseline (R2 0.0916) and the mean baseline (R2 -0.0126), and it beats Linear Regression (R2 0.3457), but 59% of the variance remains unexplained. This is a regression task; R2, RMSE and MAE are the metrics, and no classification metric is reported anywhere in this project.

The agent-based simulation (200 household agents, 30 days, hourly resolution) reproduces the two-peak daily shape only in part: its normalised daily profile correlates 0.6646 with the real profile, with 34.46% MAPE, and it misses the real load's sustained daytime plateau. The simulation is synthetic output and is labelled as such wherever it appears.

## 3. Gap

Hourly household load is spiky. Individual appliances switch on and off in minutes, and a single household's load jumps from under 0.5 kW at night to over 10 kW at peak (observed range 0.078–10.290 kW, median 0.604 kW). Calendar features (hour, day of week, month) and recent-load features (last hour, same hour yesterday, 24-hour rolling mean) describe the routine part of consumption — the morning rise and the evening peak — but they cannot see an individual appliance switching on. That is the gap this project measures rather than assumes: how much of hourly load can calendar plus lag features actually explain, and where exactly does the forecast break down?

Two concrete observations from the data frame the gap:

- The load is heavily skewed: the median reading is 0.604 kW, the 90th percentile is 2.462 kW and the 99th percentile is 4.876 kW. Most hours are quiet; a few are very large.
- The strongest single predictor is the previous hour's load (lag-1), yet even carrying last hour's value forward as the forecast (the persistence baseline) explains almost nothing (R2 0.0916), because load changes fast from one hour to the next.

## 4. Innovation

The project pairs two approaches that are usually kept apart, and checks each against the measured data instead of trusting either:

1. **An agent-based simulation built from the measured readings.** 200 household agents each get a lognormal base load, a morning peak centred on 07:00, an evening peak centred on 19:00, and a weekend boost. The agents' aggregate is normalised and compared hour by hour with the real daily profile. The simulation is treated as a hypothesis to be tested, not as data: it is labelled synthetic, and its mismatch with reality (correlation 0.6646, MAPE 34.46%) is reported as a finding, not hidden.
2. **A gradient-boosted forecaster with honest baselines.** XGBoost is scored on a chronological hold-out against Linear Regression, a persistence baseline and a mean baseline, with TimeSeriesSplit cross-validation on the training set only. The quality gate in the notebook records the verdict as ceiling-limited, not as a success: the 0.4137 R2 is the ceiling of calendar plus lag features on this series, and the report says so plainly.

## 5. Methodology

All steps are in the notebook, in order, with no markdown cells and no comments — the code and its printed outputs are the record.

1. **Load and inspect.** Read `household_power_subsample.csv` (51,882 rows, 8 columns). Print shape, dtypes, head/tail, full descriptive statistics, missing values per column, exact duplicate rows, and the distribution of global active power.
2. **Explore patterns.** Mean load by hour of day, by day of week (weekend vs weekday), and by month; peak and lowest hours; correlation of every measurement with global active power; voltage summary; sub-metering means; scatter of global intensity against active power.
3. **Clean.** Convert all seven measurement columns to numeric, drop the 649 rows with any missing measurement (51,882 → 51,233 rows), confirm 0 duplicates and 0 missing values remain.
4. **Resample to hourly.** Mean-resample the minute readings to hourly load (`load_kw`): 34,158 hours from 2006-12-16 17:00 to 2010-11-26 20:00, mean 1.095 kW.
5. **Simulate.** Run the 200-agent, 30-day agent-based simulation (seed 42), aggregate to a per-household hourly series, normalise both the simulated and real daily profiles to mean 1, and compare them by correlation and MAPE.
6. **Engineer features.** For each hour: `hour`, `day_of_week`, `month`, `is_weekend`, `lag1` (previous hour's load), `lag24` (same hour yesterday), `roll24` (24-hour rolling mean, shifted by 1). Drop the 24 warm-up rows: 34,134 rows remain.
7. **Split chronologically.** First 80% train (27,307 hours), last 20% test (6,827 hours, starting 2010-02-05 08:00). No shuffling, so no future information leaks into training.
8. **Baselines.** Persistence (forecast = last hour's load) and mean (forecast = training mean) on the test set.
9. **Train.** XGBoost (300 trees, max depth 6, learning rate 0.05, subsample 0.8, colsample_bytree 0.8, seed 42) and Linear Regression, both fit on the training set only.
10. **Validate.** 3-fold TimeSeriesSplit cross-validation (R2) on the training set for the best model.
11. **Evaluate.** Test R2, RMSE and MAE for every model and baseline; residual analysis; XGBoost feature importance; mean absolute error by hour of day.
12. **Final check.** The best model forecasts the first 3 held-out test hours, with the actual load printed next to each forecast.

## 6. Dataset

| Item | Value |
|---|---|
| File | `household_power_subsample.csv` (in this folder) |
| Rows / columns | 51,882 rows, 8 columns |
| Coverage | One household in France, 16 Dec 2006 – 26 Nov 2010 |
| Sampling | Every 40th minute of the full 2,075,259 readings |
| Columns | `datetime`, `global_active_power` (kW), `global_reactive_power`, `voltage` (V), `global_intensity` (A), `sub_metering_1`, `sub_metering_2`, `sub_metering_3` (W) |
| Missing values | 649 rows (1.25%) had a missing measurement in every measurement column; dropped |
| Duplicates | 0 exact duplicate rows |
| After cleaning | 51,233 rows, 0 missing values, 0 duplicates — 100% ready |
| Hourly series | 34,158 hours after mean resampling; 34,134 rows after feature warm-up drop |
| Load (minute level) | mean 1.092 kW, median 0.604 kW, std 1.062 kW, min 0.078 kW, max 10.290 kW |
| Load (hourly) | mean 1.095 kW, std 1.001 kW |
| Distribution | 90th percentile 2.462 kW, 99th percentile 4.876 kW; 0.87% of readings above 5 kW; 0.0% at zero |
| Voltage | mean 240.82 V, range 225.29–253.04 V |
| Sub-metering means | kitchen 1.11 W, laundry 1.32 W, water heater / air-conditioning 6.45 W |

Daily and seasonal structure in the measured data:

- **Peak hours:** 21:00 (1.900 kW), 20:00 (1.898 kW), 19:00 (1.804 kW); morning rise at 08:00 (1.478 kW). **Lowest hours:** 03:00 (0.442 kW), 04:00 (0.444 kW), 05:00 (0.452 kW).
- **Weekend vs weekday:** weekend mean 1.234 kW vs weekday 1.037 kW.
- **Months:** January highest (1.477 kW), August lowest (0.567 kW) — winter load is roughly 2.6× summer load.
- **Correlations with active power:** global intensity 0.999, sub-metering 3 (0.635), sub-metering 1 (0.487), sub-metering 2 (0.442), voltage -0.399, hour (0.295), global reactive power (0.253). Global intensity vs active power correlation is 0.9989 — intensity is effectively a rescaled copy of power, so it was not used as a forecasting feature.

![Real mean hourly load profile](figures/fig01_hourly_load_profile.png)

![Distribution of minute-level active power](figures/fig02_load_distribution.png)

![Correlation between all measurements](figures/fig03_correlation_heatmap.png)

![Mean load by month](figures/fig04_mean_load_by_month.png)

![Intensity vs active power](figures/fig05_intensity_vs_power.png)

## 7. Results

### 7.1 Model comparison (test set, 6,827 held-out hours)

| Model | R2 | RMSE (kW) | MAE (kW) | CV R2 |
|---|---|---|---|---|
| **XGBoost** | **0.4137** | **0.6395** | **0.4355** | **0.4451** |
| LinearRegression | 0.3457 | 0.6756 | 0.4798 | — |
| Persistence (lag-1) | 0.0916 | 0.7960 | 0.5134 | — |
| Mean baseline | -0.0126 | 0.8405 | 0.6830 | — |

Best model by test R2: **XGBoost**. R2 is the headline metric for this regression task. XGBoost beats Linear Regression by 0.0680 R2 points (RMSE 5.3% lower), beats persistence by 0.3221 R2 points (RMSE 19.7% lower, MAE 15.2% lower), and beats the mean baseline by 0.4263 R2 points (RMSE 23.9% lower). The mean baseline's negative R2 (-0.0126) means predicting the training mean is slightly worse than no model at all on this test period — the test period's mean load (1.019 kW) sits below the training mean (1.113 kW).

### 7.2 Agent-based simulation vs real profile

| Item | Simulated | Real (measured) |
|---|---|---|
| Per-household mean load | 0.823 kW | 1.095 kW |
| Per-household max hourly load | 1.773 kW | 10.290 kW (minute level) |
| Peak hour | 19:00 (1.96× mean) | 21:00 (1.74× mean) |
| Normalised profile correlation | **0.6646** | — |
| Normalised profile MAPE | **34.46%** | — |

The simulation gets the two-peak shape roughly right (morning and evening peaks) but underestimates the level (0.823 vs 1.095 kW), peaks two hours early, and misses the real load's sustained daytime plateau — hence the 34.46% MAPE on the normalised profile. It is a partial reproduction of the daily shape, not a match.

![Daily load profile: simulated vs real](figures/fig06_simulated_vs_real_profile.png)

### 7.3 Forecast vs actual (first 14 days of the test set)

![Forecast vs actual, first 14 days of the test set](figures/fig07_forecast_vs_actual.png)

The forecast tracks the daily rise and fall but misses the sharp upward spikes — the model follows the routine and misses the events.

### 7.4 Residuals (test set)

| Item | Value |
|---|---|
| Residual mean (actual - forecast) | -0.0203 kW |
| Residual std | 0.6392 kW |
| Share of residuals above +1 kW (missed upward spikes) | 0.0583 (5.83%) |
| Share of residuals below -1 kW | 0.0422 (4.22%) |

About 1 in 10 test hours is missed by more than 1 kW in either direction. The near-zero mean residual (-0.0203 kW) shows no systematic bias; the spread (std 0.6392 kW) is the problem, and it is driven by the upward spikes the model cannot foresee.

![Forecast residuals, test set](figures/fig08_residuals.png)

### 7.5 Feature importance (XGBoost, gain)

| Feature | Importance |
|---|---|
| lag1 | 0.4110 |
| hour | 0.1859 |
| is_weekend | 0.1150 |
| roll24 | 0.0861 |
| day_of_week | 0.0752 |
| lag24 | 0.0665 |
| month | 0.0604 |

The previous hour's load carries 41% of the model's weight, and hour of day another 19%. Together the two lag features (lag1 + lag24 + roll24) carry 0.5636 of the importance: the model is mostly extrapolating recent load, with calendar features adjusting the level.

![XGBoost feature importance](figures/fig09_feature_importance.png)

### 7.6 Error by hour of day (test-set MAE, kW)

| Hour | MAE | Hour | MAE | Hour | MAE | Hour | MAE |
|---|---|---|---|---|---|---|---|
| 0 | 0.290 | 6 | 0.336 | 12 | 0.487 | 18 | 0.512 |
| 1 | 0.265 | 7 | 0.569 | 13 | 0.547 | 19 | **0.782** |
| 2 | 0.231 | 8 | 0.367 | 14 | 0.469 | 20 | 0.563 |
| 3 | **0.195** | 9 | 0.412 | 15 | 0.512 | 21 | 0.692 |
| 4 | 0.197 | 10 | 0.380 | 16 | 0.388 | 22 | 0.555 |
| 5 | 0.223 | 11 | 0.516 | 17 | 0.498 | 23 | 0.461 |

Errors are smallest in the quiet night hours (03:00, MAE 0.195 kW) and largest in the evening peak (19:00, MAE 0.782 kW; 21:00, 0.692 kW). The model is most wrong exactly when load matters most.

## 8. Validation

### Cross-validation

3-fold TimeSeriesSplit cross-validation on the training set only, scored by R2:

| Fold | R2 |
|---|---|
| 1 | 0.4045 |
| 2 | 0.4623 |
| 3 | 0.4684 |
| **Mean** | **0.4451** |
| Std | 0.0288 |

### Train/test gap and over/underfit verdict

- CV mean R2 (train only): **0.4451**
- Held-out test R2: **0.4137**
- Gap: **0.0314** — small, and in the expected direction (test slightly below CV).

**Verdict: ceiling-limited, not overfit and not underfit in the usual sense.** The gap between CV and test (0.0314) is well inside the 0.05 tolerance the notebook's quality gate uses, so the model generalises about as well as it trains — there is no overfitting to diagnose. Nor is it a case of a model that could do much better with more tuning: the same calendar-plus-lag features cap Linear Regression at 0.3457 and XGBoost at 0.4137, and the CV folds (0.4045–0.4684) agree that the mid-0.40s is where this feature set lands. The limit is the information in the features, not the model.

### The weak-R2 discussion

R2 0.4137 means the model explains 41% of the variance in hourly load and leaves 59% unexplained. That is a weak result, and this report does not dress it up. Three facts put it in context without excusing it:

1. **It is a large improvement over doing nothing.** Persistence — the natural naive forecast for a time series — scores R2 0.0916, and the mean baseline scores -0.0126. XGBoost explains roughly 4.5× the variance persistence does.
2. **The unexplained part has a known cause.** Hourly household load is spiky: individual appliance switch-ons are events, not trends, and no feature in this set can see them coming. The residual analysis confirms it — 5.83% of test hours are under-predicted by more than 1 kW (missed upward spikes), and errors peak at 19:00–21:00, when appliances switch on in the evening.
3. **The simulation agrees.** The agent-based model, built from the same daily routine, also only partly matches reality (profile correlation 0.6646, MAPE 34.46%). Two independent approaches hitting the same wall — routine captured, events missed — is evidence the ceiling is in the data, not in one model's tuning.

What would actually move R2: appliance-level sub-metering as inputs, weather (temperature drives heating load — January mean 1.477 kW vs August 0.567 kW), occupancy signals, or a probabilistic forecast that predicts a distribution instead of a single value. Those are future work, not claims made here.

## 9. Final Prediction Demo + Verdict

The best model (XGBoost, test R2 0.4137) forecasts the first 3 held-out test hours, taken in order, with the actual load next to each:

| Hour | Predicted (kW) | Actual (kW) | Error (kW) |
|---|---|---|---|
| 1 | 2.189 | 1.450 | 0.739 |
| 2 | 1.477 | 1.648 | 0.171 |
| 3 | 1.682 | 1.423 | 0.259 |
| **Mean absolute error on these 3 hours** | | | **0.39 kW** |

**Verdict:** the demo matches the headline result. Two of the three forecasts land within 0.26 kW, but the first hour is over-predicted by 0.739 kW — the model expected the previous hour's high load to persist and it did not. The 3-hour MAE of 0.39 kW sits close to the full-test MAE of 0.4355 kW, so the demo is representative, not cherry-picked. The honest summary stands: a useful improvement over naive baselines, a weak forecaster in absolute terms, and a model whose errors concentrate in the evening peak hours where load is highest.

## 10. Future Plan

1. **Add weather features.** Temperature is the clearest missing driver — winter load is ~2.6× summer load. Daily temperature and heating-degree days should lift R2 the most.
2. **Use the sub-metering channels as inputs.** Sub-metering 3 alone correlates 0.635 with total load; its lags could warn of appliance switch-ons the total-load lags miss.
3. **Predict a distribution, not a point.** A quantile or probabilistic forecast would be honest about the spikes: report a prediction interval per hour instead of a single value that is wrong by 1 kW one hour in ten.
4. **Improve the agent-based simulation.** Calibrate agent parameters against the real profile instead of fixing them (peak hours, weekend boost, base-load distribution), add a daytime plateau component the current two-Gaussian shape misses, and re-check the normalised profile correlation and MAPE.
5. **Try sequence models.** An LSTM or temporal-convolution model on the hourly series could use longer context than lag1/lag24/roll24; compare on the same chronological split and the same baselines before reporting any gain.
6. **Shorten the horizon.** A 1-hour-ahead forecast is the hardest useful case; test 15-minute-ahead forecasting on the minute-level data, where persistence is stronger and the spikes are more localised.

## 11. References

- Individual household electric power consumption dataset, UCI Machine Learning Repository — minute-level readings from one household in France, December 2006 to November 2010 (2,075,259 readings; this project uses every 40th minute, 51,882 rows).
- XGBoost — gradient-boosted decision trees, used here with 300 trees, max depth 6, learning rate 0.05, subsample 0.8, colsample_bytree 0.8, seed 42.
- scikit-learn — Linear Regression, TimeSeriesSplit cross-validation, R2 / RMSE / MAE scoring.
- pandas, NumPy, matplotlib, seaborn — data handling and figures.

## 12. Reproducibility

- **Notebook:** `57-agent-based-energy-modelling-github.ipynb` — 32 code cells, 0 markdown cells, 0 comments, fully executed with stored outputs (32/32 cells executed, 0 error outputs). The last cell is the final prediction cell.
- **Data:** `household_power_subsample.csv` in the same folder as the notebook. The notebook reads it by filename from its own folder.
- **Environment:** Python 3 with pandas, NumPy, matplotlib, seaborn, scikit-learn and XGBoost. All randomness is seeded (NumPy default RNG seed 42 for the simulation; XGBoost `random_state=42`).
- **Splits and validation:** chronological 80/20 split (27,307 train / 6,827 test hours, test from 2010-02-05 08:00); 3-fold TimeSeriesSplit cross-validation on the training set only.
- **Results file:** `results_summary.csv` records the per-model R2, RMSE, MAE and CV score. Every number in this report comes from the notebook's stored outputs or from that file.
- **Figures:** `figures/` holds the 9 PNGs extracted from the notebook's stored image outputs (hourly profile, load distribution, correlation heatmap, monthly means, intensity scatter, simulated vs real profile, forecast vs actual, residuals, feature importance).
- **Re-run:** open the notebook, confirm `household_power_subsample.csv` sits beside it, run all cells top to bottom. The final cell prints the 3-hour prediction demo; the quality-gate cell prints the test R2, RMSE, MAE, CV R2, simulation profile correlation and MAPE, and the verdict.
