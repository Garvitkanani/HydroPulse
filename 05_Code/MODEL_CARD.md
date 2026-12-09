# Model card: HydroPulse-SVR v1.3

## Model details
- **Name / version:** HydroPulse-SVR, v1.3 (code and model unchanged from v1.2; v1.3 adds `evaluation.py`, tests and documentation).
- **Type:** Support Vector Regression, RBF kernel (C = 200, epsilon = 10, gamma = 0.002), inside `StandardScaler`; 11 input features; 66 support vectors.
- **Task:** forecast the **next-month inflow deficit (%)** of the KRS reservoir (Cauvery Basin, India) from ENSO indices and current hydrology.
- **Files:** `models/svr_model.pkl`, `models/scaler.pkl`. Trained by `train_model.py` (seed 42).

## Intended use
- **Decision-support indicator and teaching example** for how ENSO and reservoir hydrology relate to inflow deficit. It is a college machine-learning project.
- **Not an operational forecast.** Do not use it for dam release, power scheduling, flood warning or water-allocation decisions.

## Data
- ENSO indices (SOI, SST anomaly) from `data/merged_enso.csv` (ENSOcast); KRS daily reservoir data (WRI, 3,653 days) and gauge rainfall; World Bank ERA5 rainfall as a reference column only.
- Window Jan 2011 - Dec 2020, 116 usable months. Split: train Apr 2011 - Dec 2015 (57), validation 2016-2017 (24), test Jan 2018 - Nov 2020 (35).
- **ONI is rebuilt** as the trailing 3-month mean of `SST_Anomaly`, because the source ONI column was corrupt. It is not the official NOAA ONI.

## Target and surrogate caveat
- Target: `deficit_pct_next`, the next-month deficit against the 2011-2015 monthly normal inflow, clipped at the 2nd/98th percentile of pre-test rows ([-76.6, 84.5]).
- **No hydropower generation data was available or used.** KRS is mainly an irrigation dam; inflow deficit is only a surrogate indicator of downstream water and power risk. The model does not predict MWh.

## Method
Chronological split; `GridSearchCV` with `TimeSeriesSplit(4, gap=1)` on the 81 pre-test rows with the scaler inside the pipeline; test set used once. Baselines: Linear, Ridge, Random forest, persistence, climatology. Extended evaluation (v1.3): moving-block bootstrap (block 3, 2000 resamples), Diebold-Mariano tests, rolling origin 2016-2020, lead times 1/3/6 months, permutation importance, split-conformal intervals.

## Metrics (test, n = 35 months, percentage points; 95% block-bootstrap CI; `models/metrics_ci.csv`)

| Model | RMSE | R2 | Skill vs climatology |
|---|---|---|---|
| SVR-RBF | 49.6 [37.7, 62.2] | 0.329 [-0.094, 0.546] | 0.386 [0.032, 0.654] |
| Linear | 47.8 [38.4, 58.7] | 0.376 [-0.041, 0.568] | 0.430 [0.122, 0.650] |
| Ridge | 48.3 [38.7, 59.6] | 0.362 [-0.078, 0.563] | 0.416 [0.100, 0.644] |
| Random forest | 53.2 [41.8, 65.3] | 0.228 [-0.131, 0.382] | 0.294 [-0.050, 0.564] |
| Persistence | 67.0 [41.9, 94.2] | -0.225 [-1.681, 0.473] | -0.120 [-1.309, 0.600] |
| Climatology (0) | 63.3 [56.2, 71.0] | -0.094 | 0 |

- **Every R2 interval includes zero.** The SVR, Linear and Ridge have positive skill over climatology at 1 month. The SVR is **not significantly different** from Linear (Diebold-Mariano p = 0.48) and is not shown to be better than any baseline except, suggestively, persistence.
- Rolling origin 2016-2020 (59 months): pooled SVR RMSE 48.7 / R2 0.240, Linear 52.2 / 0.125 (the reverse of the single split); per-year R2 is unstable.

## Ablation and lead-time findings (`models/ablation.csv`, `models/lead_time.csv`)
- Removing ENSO features at 1 month: SVR R2 0.329 with vs 0.334 without; Linear 0.376 vs 0.364. Neither is meaningful at n = 35.
- **ENSO gain is not demonstrated for the SVR at 1, 3 or 6 months** (all intervals include zero). The one Linear interval that excludes zero (h = 3, +0.118 [+0.019, +0.276]) is one of nine unadjusted intervals, and that full Linear model is worse than climatology (R2 -0.158).
- **No model clearly beats climatology beyond 1 month** (SVR skill 0.050 [-0.420, 0.452] at h = 3; 0.093 [-0.442, 0.531] at h = 6).
- Permutation importance is dominated by the current deficit (inflow memory group 15.98 +/- 4.34); the ENSO group is about noise (1.00 +/- 1.27).
- Prediction intervals (split conformal, 24 calibration residuals): half-widths 49.6 (80%) and 56.6 (90%) points. **They under-cover on the test months: 77.1% and 82.9%.**

## Limitations
Surrogate target; 35 test months, one major El Nino event (2015-16), one regulated reservoir, one decade; test metrics use the clipped target (SVR RMSE is 64.68 against the unclipped target); the hyper-parameter grid was widened once after test results were seen (small optimistic bias) and epsilon sits at the grid edge; rebuilt, non-official ONI; bootstrap CIs are probably too narrow at 3 and 6 months; the intervals are wide and under-cover; hydropower capacities quoted in the docs are unverified public figures.

## Ethical and safety notes
A forecast this uncertain can mislead if read as a prediction of shortages. Show the prediction range, never a single number alone, and say that it is not an official KRS or Karnataka product. Do not use it to allocate water or power between users. The assistant text in the dashboard is generic guidance, not policy. No personal data is used.

## How to reproduce
```
cd hydropulse-svr
pip install -r requirements.txt        # exact versions: requirements-lock.txt
python train_model.py                  # model, metrics.csv, ablation.csv
python evaluation.py                   # CIs, lead time, importance, intervals (seed 42)
python -m unittest discover -s tests -v
```
Or run `run_all.ps1` (Windows) / `run_all.sh`. All input data is in `data/`.

## Version
v1.3. History: v1.2 removed leakage and rebuilt the corrupt ONI; v1.3 added the extended evaluation. See `README.md` (Section 4A and revision history).
