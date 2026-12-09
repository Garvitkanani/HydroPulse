# HydroPulse-SVR
## Next-Month KRS Reservoir Inflow Deficit Forecasting with Support Vector Regression (ENSO + Hydrology)

**College project | Machine Learning for Hydropower-Risk Assessment**
Problem statement: *Machine Learning Approach for Predicting Hydropower Generation Deficits during El Niño Years using Support Vector Regression*
Study area: KRS reservoir, Cauvery Basin, India | Data window: 2011-2020 | Version: v1.3

---

> ### Scope and surrogate target
> - **Actual hydropower generation data is not available** to this project, and none is used.
> - KRS is primarily an **irrigation dam** with a small installed hydropower capacity (reported 4.8 MW). The downstream Shivanasamudra (reported 96 MW) and Mettur (reported 200 MW) stations are also named in the problem framing. These capacity figures come from public sources and **have not been verified in this repository**.
> - The model therefore predicts the **next-month reservoir inflow deficit (%)** and treats it as a *surrogate indicator* of downstream hydropower and water-supply risk. It does not predict MWh, and no claim is made that it measures generation.

> ### Data-quality note: ONI rebuilt
> The ONI column in the source file (`data/merged_enso.csv`, from ENSOcast) was found to be **corrupt** by checking month-to-month jumps: it moves by 2-3 °C between adjacent months (for example -1.6 to +1.5 between 2011-02 and 2011-03) while the `SST_Anomaly` column it should derive from stays smooth. ONI is therefore **rebuilt** as the trailing 3-month mean of `SST_Anomaly` (see Section 3). The source column is kept only as `ONI_source`.

---

## 1. Headline findings (read this first)

On the held-out test period (Jan 2018 - Nov 2020, n = 35 months, 1-month lead):

1. **Linear Regression is the best test model** (RMSE 47.77, R² 0.376). Ridge sits between it and the SVR (RMSE 48.34, R² 0.362). **SVR-RBF is close behind** (RMSE 49.56, R² 0.329). The R² gap between Linear and SVR is about 0.05, which is within noise at n = 35. **The SVR is not shown to be superior** to the simple linear models; the SVR has the lowest MAE (37.68 vs 38.03 for Linear), again by a margin too small to matter.
2. SVR is **clearly better than Random Forest** (RMSE 53.15, R² 0.228) and than **naive persistence** (RMSE 66.95, R² -0.225).
3. **ENSO features add little predictive skill at a 1-month lead.** Removing the four ENSO features (ONI, SOI, ONI_lag2, ONI_lag3) leaves SVR essentially unchanged (R² 0.329 with ENSO vs 0.334 without) and changes Linear only slightly (0.376 with vs 0.364 without). Neither difference is meaningful at n = 35.
4. The ENSO-to-deficit relationship **is visible** in phase means and in weak-to-moderate correlations (r about +0.25 to +0.30, Section 8), but beyond the hydrology features (current inflow, rainfall, storage, deficit) it adds little 1-month-ahead skill in this sample.

5. **Extended evaluation (v1.3, Section 4A).** With 95% moving-block bootstrap intervals, every test R2 interval includes zero. SVR, Linear and Ridge have positive skill over climatology at a 1-month lead (skill 0.39, 0.43, 0.42), but the SVR is not significantly different from Linear (Diebold-Mariano p = 0.48). Beyond 1 month no model clearly beats climatology, and an ENSO gain is not demonstrated for the SVR at 1, 3 or 6 months. The 80% / 90% prediction intervals under-cover on the test months (77% / 83%) because calibration used only 24 residuals.

These are reported as findings and limitations. See Section 11 for the reasons (small n, one major El Niño event, 1-month lead, clipped test target, grid widened after seeing test results).

---

## 2. Project objective

Forecast **next-month KRS inflow deficit (%)** from ENSO indices (ONI, SOI) and current basin hydrology, and measure how much an SVR-RBF model adds over simpler baselines.

Hypothesised chain (motivation only; the data here test just part of it):
> El Niño -> weaker south-west monsoon -> lower Cauvery-basin inflow -> inflow deficit -> downstream water / hydropower risk

**Target definition** ([data_pipeline.py](data_pipeline.py)):

```
normal_inflow(m)  = mean KRS inflow for calendar month m over 2011-2015 (TRAIN_YEARS)
deficit_pct(t)    = (normal_inflow(m) - inflow(t)) / normal_inflow(m) * 100
target(t)         = deficit_pct(t+1)            -> column deficit_pct_next
```
Positive = below-normal inflow (risk); negative = above-normal inflow (surplus).

---

## 3. Methodology

| Step | What the code does |
|------|--------------------|
| Data collection | Merges 3 read-only sources: ENSO indices (ENSOcast), KRS daily reservoir data (IndiaWRI), and World Bank ERA5 monthly rainfall (reference only) |
| ONI construction | The source ONI is corrupt (see the data-quality note). `load_enso()` rebuilds **ONI as the trailing 3-month mean of `SST_Anomaly` (months t-2..t)**. It is trailing, not centred, because a centred mean at month t would use month t+1, which is unknown when the forecast is made. `ONI_source` keeps the original column. Rebuilt ONI is not the official NOAA ONI |
| ENSO phase | `ENSO_Phase` is recomputed from the rebuilt ONI with a simple threshold: ONI >= +0.5 = El Niño, ONI <= -0.5 = La Niña, otherwise Neutral. NOAA's additional rule (5 consecutive overlapping seasons) is **not** applied |
| Aggregation | Daily KRS data -> monthly (inflow/outflow cusecs -> MCM, end-of-month storage and level, summed gauge rainfall) |
| Rainfall | **One source for all months: WRI gauge rainfall (`rainfall_wri_mm`)**, used as feature `rainfall_mm`. The World Bank series (`rainfall_wb_mm`) is a reference column only (Section 5) |
| Features | 11 features (Section 6): ONI, SOI, ONI lags 2 and 3, rainfall, inflow, inflow lag 1, storage %, month sin/cos, current deficit |
| Target | Next-month deficit %, normals from 2011-2015 only, winsorized at the 2nd/98th percentile (bounds from pre-test rows only) |
| Split | Chronological: train Apr 2011 - Dec 2015 (57), validation Jan 2016 - Dec 2017 (24), test Jan 2018 - Nov 2020 (35) |
| Tuning | `GridSearchCV` with `TimeSeriesSplit(n_splits=4, gap=1)` on all 81 pre-test rows (train + validation), using `Pipeline(StandardScaler, SVR)` so the scaler is re-fit inside every CV fold |
| Final model | Scaler and SVR re-fit on the 81 pre-test rows with the best parameters; test set evaluated once |
| Baselines | Linear Regression, Ridge (alpha = 1.0), Random Forest (100 trees), persistence |
| Ablation | Same tuned SVR and a Linear model with the 4 ENSO features removed |
| Reproducibility | Random seed 42; `train_model.py` always rebuilds the dataset (no cached `master_data.csv`) |

### Leakage controls actually implemented

| Control | Where |
|---------|-------|
| Monthly normals use **2011-2015 only** (`TRAIN_YEARS = range(2011, 2016)`). An earlier version included 2016, a validation year | [config.py](config.py), `build_target()` |
| Winsorization bounds are computed from **pre-test rows only** (<= 2017-12), then applied to all rows. Bounds: **[-76.6%, 84.5%]** | `clean_dataset()` |
| The unclipped target is kept as `deficit_pct_next_raw` (about **-187.5% to +95.3%**) | `clean_dataset()` |
| Rebuilt ONI uses months t-2..t only (trailing mean), so it does not look ahead | `load_enso()` |
| All lag features use past values only; the target is `shift(-1)` of the deficit | `engineer_features()`, `build_target()` |
| Strictly chronological split, no shuffling; CV uses `TimeSeriesSplit` with a 1-month gap | [train_model.py](train_model.py) |
| Scaler is fit inside each CV fold (Pipeline) and, for the final model, on pre-test rows only | `train_svr()`, `fit_scaler()` |
| Test set is used once for the final evaluation | `train_and_evaluate()` |

### Known limits of these controls (not eliminated)

- **The hyper-parameter grid was widened once after test results had been seen**, so the reported test scores carry a small optimistic bias.
- Normals (2011-2015) and clip bounds (<= 2017-12) are fixed **before** CV and are not recomputed inside each CV fold, so CV RMSE is somewhat optimistic. They never use the test period.
- The tuned epsilon (10) sits at the **top edge** of its grid, so the grid may still be too narrow; this reflects a noisy target.
- Test metrics are computed against the **clipped** target (Section 11).
- The rebuilt ONI depends on the `SST_Anomaly` column being correct; its baseline period and source were not verified here.

---

## 4. Results

### 4.1 Test-set performance (Jan 2018 - Nov 2020, n = 35)

Source: [models/metrics.csv](models/metrics.csv). Metrics are in percentage points of deficit, computed against the clipped target.

| Model | RMSE | MAE | R² | MBE | Within ±10 pts | Within ±20 pts |
|-------|-----:|----:|---:|----:|---------------:|---------------:|
| Linear Regression | **47.77** | 38.03 | **0.376** | -1.13 | 14.3% | 28.6% |
| Ridge (alpha=1.0) | 48.34 | 38.17 | 0.362 | -1.97 | 17.1% | 25.7% |
| SVR-RBF (C=200, epsilon=10, gamma=0.002) | 49.56 | **37.68** | 0.329 | -2.05 | 17.1% | 28.6% |
| Random Forest (100 trees) | 53.15 | 43.68 | 0.228 | -0.85 | 11.4% | 22.9% |
| Persistence (naive) | 66.95 | 43.71 | -0.225 | -6.15 | 17.1% | 48.6% |

Reading the table:
- **Linear Regression is the best test model; SVR-RBF is close behind, with Ridge between them.** The spread among the three is about 1.8 RMSE points and about 0.05 R², within noise at n = 35 (test target standard deviation about 61 points). The SVR is **not** shown to be better than the linear models.
- SVR is clearly better than Random Forest and persistence.
- Persistence has the **highest share of predictions within ±20 points** even though its RMSE and R² are the worst: it is accurate in calm months and badly wrong in transitions and flood months. Its predictor uses the unclipped current deficit, so extreme months (for example Aug 2018) hit it harder.
- Errors are large in absolute terms: RMSE of 48-50 points against a test standard deviation of 61; R² of 0.33-0.38 means roughly a third of the variance is explained.

### 4.2 ENSO ablation

Source: [models/ablation.csv](models/ablation.csv). Same tuned hyper-parameters, same split; ENSO features (ONI, SOI, ONI_lag2, ONI_lag3) removed.

| Model | RMSE | MAE | R² |
|-------|-----:|----:|---:|
| SVR-RBF (with ENSO) | 49.56 | 37.68 | 0.329 |
| SVR-RBF (no ENSO) | 49.38 | 37.69 | 0.334 |
| Linear (with ENSO) | 47.77 | 38.03 | 0.376 |
| Linear (no ENSO) | 48.23 | 37.34 | 0.364 |

**Interpretation:** ENSO features give **no clear gain for the SVR** (R² 0.329 vs 0.334) and a **small gain for Linear** (0.364 to 0.376). Neither difference is meaningful at n = 35. A plausible explanation is that ENSO acts through monsoon rainfall and inflow, which the hydrology features already capture one month ahead. This test does not show ENSO is irrelevant at longer leads or in other samples.

### 4.3 In-sample vs out-of-sample

The final SVR is re-fit on train + validation, so the `train` and `val` rows in [models/predictions.csv](models/predictions.csv) are **in-sample**; only `test` is out-of-sample. Recomputed from that file (clipped target), in-sample RMSE is **36.35** (train) and **32.59** (validation) against **49.56** on test, so any full-period predicted-vs-actual chart looks better than true forecast skill.

Best grid-search setting: C = 200, epsilon = 10, gamma = 0.002; CV RMSE (4-fold TimeSeriesSplit, pre-test rows) = **43.28%**; the saved model has **66** support vectors out of 81 training rows.

---

## 4A. Extended evaluation (evaluation.py)

*Added in v1.3.* `evaluation.py` adds uncertainty, robustness and lead-time analysis **without changing** `train_model.py`, `data_pipeline.py` or `config.py`; it reads the saved model and writes new files into `models/`. Run it with `python evaluation.py` (seed 42, about 1-2 minutes; it needs `models/svr_model.pkl` and `models/scaler.pkl`, so run `train_model.py` first). A hand-written digest of the numbers is in [models/EVALUATION_SUMMARY.md](models/EVALUATION_SUMMARY.md).

Protocol: targets are the clipped targets of the main run; confidence intervals (CIs) are 95% **moving-block bootstrap** intervals (block length 3, 2000 resamples), because adjacent months are autocorrelated. The point values below are the same as `metrics.csv` (for example Linear RMSE 47.77 there, 47.8 here). The persistence forecast is the unclipped current deficit; "climatology" is the training-period normal, that is a deficit of 0.

**Output files** (all in `models/`):

| File | Content |
|------|---------|
| `metrics_ci.csv` | Test RMSE, MAE, R2 and skill vs climatology with 95% CIs, six forecasts |
| `paired_tests.csv` | SVR vs Linear / Ridge / Random forest / Persistence: squared-error difference, bootstrap CI, Diebold-Mariano test |
| `rolling_origin.csv` | Expanding-window evaluation, test years 2016-2020 (59 out-of-sample months), per fold and pooled |
| `lead_time.csv` | Horizons h = 1, 3, 6 months (fixed in advance), full / no-ENSO / ENSO-only models, ENSO gain with CIs |
| `feature_importance.csv` | Permutation importance of the saved SVR on the 35 test months (30 repeats), single features and groups |
| `intervals.csv`, `conformal.json` | Split-conformal 80% and 90% prediction intervals for the 35 test months, and their half-widths and coverage |
| `EVALUATION_SUMMARY.md` | Short written digest of the above (hand-written, not generated) |
| `figures/*.png` (next to `models/`) | Poster/paper figures drawn from these CSVs: `metrics_ci`, `lead_time_r2`, `enso_gain`, `feature_importance`, `rolling_origin`, `model_comparison`, `oni_timeline` (plotted with matplotlib, which is not a project dependency; the plotting script is not part of the repository) |

**1. Test accuracy with uncertainty** (`metrics_ci.csv`, n = 35)

| Model | RMSE [95% CI] | R2 [95% CI] | Skill vs climatology [95% CI] |
|---|---|---|---|
| SVR-RBF | 49.6 [37.7, 62.2] | 0.329 [-0.094, 0.546] | 0.386 [0.032, 0.654] |
| Linear | 47.8 [38.4, 58.7] | 0.376 [-0.041, 0.568] | 0.430 [0.122, 0.650] |
| Ridge | 48.3 [38.7, 59.6] | 0.362 [-0.078, 0.563] | 0.416 [0.100, 0.644] |
| Random forest | 53.2 [41.8, 65.3] | 0.228 [-0.131, 0.382] | 0.294 [-0.050, 0.564] |
| Persistence | 67.0 [41.9, 94.2] | -0.225 [-1.681, 0.473] | -0.120 [-1.309, 0.600] |
| Climatology (0) | 63.3 [56.2, 71.0] | -0.094 | 0 |

- **Every R2 interval includes zero.** At n = 35 no model's R2 is distinguishable from zero.
- **SVR, Linear and Ridge beat climatology at a 1-month lead**: their skill intervals stay above zero (SVR 0.386 [0.032, 0.654]). Random forest and persistence do not show this (persistence has a negative point skill, -0.120, with a very wide interval).
- **SVR vs Linear/Ridge is not significantly different** (`paired_tests.csv`): squared-error difference SVR minus Linear +174 [-210, 628], Diebold-Mariano p = 0.48; vs Ridge +120 [-217, 506], p = 0.55; vs Random forest -369 [-1308, 624], p = 0.54. Only the comparison with persistence is borderline: the bootstrap interval excludes zero (-2027 [-5242, -106]) but the Diebold-Mariano test does not (p = 0.13), so call it suggestive, not demonstrated.

**2. Rolling origin, test years 2016-2020** (`rolling_origin.csv`; the model is re-tuned and re-fit on all earlier months for each test year)

| Model | Pooled RMSE | Pooled R2 |
|---|---:|---:|
| SVR-RBF | 48.7 | 0.240 |
| Ridge | 50.9 | 0.169 |
| Random forest | 51.8 | 0.139 |
| Linear | 52.2 | 0.125 |
| Persistence | 59.7 | -0.145 |
| Climatology (0) | 63.2 | -0.281 |

Pooled over 59 out-of-sample months the **SVR ranks first, the reverse of the single test split** (where Linear was first). Per-year R2 is very unstable: for 2016 it is -2.122 for the SVR and -8.046 for Linear, because 2016 deficits barely vary. The ranking is unsettled.

**3. Lead time: does skill or ENSO help at 3 and 6 months?** (`lead_time.csv`)

Test R2 by horizon (hyper-parameters re-tuned per horizon; the h = 1 row trains on 80 rows, target month up to Dec 2017, as fixed in advance, so it differs from `metrics.csv` by at most 0.010 in R2):

| Model (R2) | h = 1 (n = 35) | h = 3 (n = 33) | h = 6 (n = 30) |
|---|---:|---:|---:|
| SVR full | 0.328 | -0.010 | 0.012 |
| SVR no-ENSO | 0.328 | -0.045 | 0.057 |
| Linear full | 0.370 | -0.158 | -0.116 |
| Linear no-ENSO | 0.354 | -0.276 | -0.229 |
| Linear ENSO-only | 0.083 | 0.118 | -0.038 |
| Persistence | -0.226 | -1.788 | -3.064 |
| Climatology | -0.093 | -0.063 | -0.089 |

ENSO gain = R2(full model) - R2(same model without the four ENSO features), same hyper-parameters, 95% CI:

| Horizon h (months) | n | SVR ENSO gain [95% CI] | Linear ENSO gain [95% CI] |
|---|---:|---|---|
| 1 | 35 | 0.000 [-0.071, +0.082] | +0.016 [-0.038, +0.089] |
| 3 | 33 | +0.034 [-0.050, +0.132] | +0.118 [+0.019, +0.276] |
| 6 | 30 | -0.045 [-0.436, +0.244] | +0.112 [-0.103, +0.440] |

- **Beyond 1 month no model clearly beats climatology.** SVR skill vs climatology: h = 1 0.385 [0.033, 0.653]; h = 3 0.050 [-0.420, 0.452]; h = 6 0.093 [-0.442, 0.531]. The latter two intervals include zero by a wide margin. Persistence is far worse than climatology at h = 3 and 6 (R2 -1.788, -3.064).
- **ENSO gain is not demonstrated for the SVR at 1, 3 or 6 months** (all three intervals include zero). Retuning the no-ENSO SVR (extra rows in the CSV) gives SVR gains of +0.016 (h = 3) and +0.055 (h = 6), still not demonstrated.
- The single Linear interval that excludes zero (h = 3, gain +0.118) is **one of nine unadjusted gain intervals**, and the full Linear model there is itself worse than climatology (R2 -0.158); the ENSO features only make a poor model less poor. The ENSO-only Linear model has R2 0.118 at h = 3, also not shown to beat climatology (skill 0.171 [-0.163, 0.461]).
- Block length 3 is short for h = 3 and 6, where forecast errors overlap, so these CIs are probably too narrow.

**4. Which features matter?** (`feature_importance.csv`, saved SVR, increase in test RMSE when a feature is permuted, mean +/- sd over 30 repeats)

- By feature: `deficit_pct` 7.84 +/- 3.55, `month_cos` 0.96 +/- 0.41, `inflow_mcm` 0.57 +/- 1.49, `inflow_lag1_mcm` 0.38 +/- 0.19; everything else is within noise.
- By group: inflow memory (inflow, lag-1 inflow, current deficit) 15.98 +/- 4.34; ENSO 1.00 +/- 1.27; seasonal 0.93 +/- 0.34; storage and rain -0.81 +/- 1.16.
- The SVR is dominated by the **current deficit (inflow memory)**; the ENSO group is about noise, consistent with the ablation.

**5. Prediction intervals** (`intervals.csv`, `conformal.json`)

Split conformal: the interval is the SVR forecast plus or minus a half-width taken from out-of-sample residuals. The calibration set is only **24 residuals** (the 2016 and 2017 rolling-origin folds). Half-widths: 80% = 49.6 points, 90% = 56.6 points (full widths 99 and 113 points, against a test-target standard deviation of about 61).

| Nominal level | Half-width (points) | Test coverage (n = 35) |
|---|---:|---:|
| 80% | 49.6 | 77.1% |
| 90% | 56.6 | 82.9% |

**Both intervals under-cover on the test months** (77% instead of 80%, 83% instead of 90%). The shortfall is plausibly due to calibrating on only 24 residuals from two years that differ from the 2018 flood regime; with 35 autocorrelated months, a gap of this size is within sampling noise, but it points to mild under-coverage. Treat the intervals as indicative. They are also wide: the 80% interval is about 99 points across, against a clipped target range of about 161 points (-76.6 to +84.5).

**Honest reading**

- The SVR **has skill over climatology at a 1-month lead** (as do Linear and Ridge), but every R2 interval includes zero and the SVR is **not shown to differ from Linear or Ridge** (Diebold-Mariano p about 0.48).
- **ENSO gain is not demonstrated for the SVR at 1, 3 or 6 months.** The one Linear interval that excludes zero is a cautious, unadjusted result for a model that is worse than climatology at that horizon.
- **No model clearly beats climatology beyond 1 month.** Skill falls with lead time and ENSO does not rescue it.
- The model ranking depends on the evaluation: Linear leads on the single test split, the SVR leads in the pooled rolling-origin evaluation, and per-year scores swing widely.
- The SVR leans on the current deficit and inflow memory; ENSO features contribute about noise.
- The 80% and 90% prediction intervals are wide and under-cover on the test months because calibration used only 24 residuals.
- Everything rests on 35 test months, one major El Nino event and one reservoir.

**Reproduce:** `python train_model.py` (if `models/svr_model.pkl` is missing), `python evaluation.py`, then `python -m unittest discover -s tests -v` (14 tests; they read `models/` and do not modify it).

---

## 5. Data

| Item | Detail |
|------|--------|
| ENSO source | [data/merged_enso.csv](data/merged_enso.csv) (from ENSOcast): 516 monthly rows, Jan 1982 - Dec 2024 (43 years). Only the 2011-2020 overlap is used. ONI is rebuilt from `SST_Anomaly` (Section 3) |
| Reservoir source | [data/KRS_wri_jan2011_dec2020.csv](data/KRS_wri_jan2011_dec2020.csv) (from reservoir-water-level-forecasting): 3,653 daily records, 2011-2020 |
| Rainfall (feature) | WRI gauge rainfall, summed monthly, all 120 months |
| Rainfall (reference) | World Bank ERA5 monthly point series, kept as `rainfall_wb_mm`. It only has complete months to Dec 2016 (then January only), so it cannot be a single consistent feature across the validation/test boundary |
| WB vs WRI agreement | On the 69 complete overlapping months in the master table (Apr 2011 - Dec 2016): WB/WRI sum ratio 1.01 (WRI/WB 0.99), correlation 0.82 (recomputed; the pipeline comment quotes 0.84 over a slightly different set of months) |
| Months | 120 (Jan 2011 - Dec 2020) |
| Usable rows | **116** (3 lost to lag features, 1 final month has no t+1 target) |
| Master table | `models/master_data.csv`: **116 rows x 29 columns**, Apr 2011 - Nov 2020 (includes `ONI_source` and `deficit_pct_next_raw`) |
| Predictions table | `models/predictions.csv`: 116 rows x 11 columns, with a `split` label |
| Storage % | `storage_pct_frl` = end-of-month storage divided by the **maximum observed storage, 49.45 TMC**, x 100. A proxy for the KRS gross storage at FRL (124.8 ft); not an independently verified capacity |

Aug 2018 is the extreme flood month: inflow was about **2.9x** its calendar-month normal (2,898 MCM vs a 2011-2015 normal of 1,008 MCM), a deficit of -187.5%.

**ONI check (2011-2020, from the ENSOcast file):** the largest month-to-month jump is **3.1 °C in the source ONI** (5 jumps of 2 °C or more) versus **0.67 °C in the rebuilt ONI** (none of 2 °C or more); the `SST_Anomaly` column itself never jumps by more than 1.04 °C. Examples (source ONI -> rebuilt ONI): 2011-03 +1.5 -> -1.14; 2016-03 +0.5 -> +2.20; 2017-03 +2.5 -> +0.03.

---

## 6. Features and target

| # | Feature | Description |
|---|---------|-------------|
| 1 | ONI | Rebuilt ONI (°C): trailing 3-month mean of `SST_Anomaly` |
| 2 | SOI | Southern Oscillation Index |
| 3 | ONI_lag2 | Rebuilt ONI 2 months earlier |
| 4 | ONI_lag3 | Rebuilt ONI 3 months earlier |
| 5 | rainfall_mm | Monthly rainfall, WRI gauge (`rainfall_wri_mm`) |
| 6 | inflow_mcm | Current-month inflow (MCM) |
| 7 | inflow_lag1_mcm | Previous-month inflow (MCM) |
| 8 | storage_pct_frl | End-of-month storage as % of max observed (49.45 TMC) |
| 9 | month_sin | sin(2π·month/12) |
| 10 | month_cos | cos(2π·month/12) |
| 11 | deficit_pct | Current-month deficit % (autoregressive; known before predicting t+1) |

**Target:** `deficit_pct_next` (clipped to [-76.6, 84.5]); unclipped version `deficit_pct_next_raw`. Twelve target values differ from raw after clipping (4 pre-test rows, 8 test rows).

Pearson correlation of each feature with `deficit_pct_next` (n = 116, recomputed from `master_data.csv`):

| Feature | r | Feature | r |
|---------|--:|---------|--:|
| deficit_pct | +0.587 | month_sin | +0.259 |
| inflow_mcm | -0.385 | inflow_lag1_mcm | -0.227 |
| rainfall_mm | -0.368 | SOI | -0.192 |
| storage_pct_frl | -0.346 | month_cos | +0.162 |
| ONI_lag3 | +0.297 | ONI_lag2 | +0.296 |
| ONI | +0.279 | | |

---

## 7. Model configuration

| Parameter | Value |
|-----------|-------|
| Kernel | RBF |
| Grid: C | 10, 50, 100, 200, 500 |
| Grid: epsilon | 0.5, 1, 2, 5, 10 |
| Grid: gamma | 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, `scale` |
| Best | C = 200, epsilon = 10 (grid edge), gamma = 0.002 |
| CV | `TimeSeriesSplit(n_splits=4, gap=1)` on 81 pre-test rows; scoring = negative RMSE |
| CV RMSE (best) | 43.28% |
| Scaling | `StandardScaler` inside the CV Pipeline; final scaler fit on the 81 pre-test rows |
| Random seed | 42 |

---

## 8. ENSO analysis (recomputed from `models/master_data.csv` with the rebuilt ONI)

### 8.1 Deficit by ENSO phase (all 116 usable months)

| ENSO phase | n | Mean `deficit_pct_next` (clipped) | Median `deficit_pct_next` | Mean `deficit_pct` (current month) |
|------------|--:|----------------:|-----------:|-----------:|
| El Niño | 33 | +42.6% | +48.6% | +43.4% |
| Neutral | 63 | +6.8% | +10.0% | +0.4% |
| La Niña | 20 | +15.1% | -8.2% | +14.5% |

Mean of the unclipped `deficit_pct_next_raw`: El Niño +41.1%, Neutral +2.2%, La Niña +15.1%.

What this shows and does not show:
- **El Niño months have by far the largest average deficit** (about +43%), consistent with the hypothesised direction.
- The ordering is **not monotonic**: La Niña (+15%) averages a larger deficit than Neutral (+7%), and La Niña is **not a surplus** on average, although its median is negative (-8%), so the mean is driven by a few large-deficit months. With only 20 La Niña months, this ordering should not be interpreted physically.
- Phase membership is clustered in time (all 12 months of 2015 are El Niño, plus 8 of 12 in 2019), so the effective number of independent events is small. These are descriptive means, not a tested effect.
- Earlier documents quoted phase means from earlier pipelines (and an earlier, corrupt ONI); those values no longer hold.

### 8.2 Test-period breakdown (from `models/predictions.csv`, clipped target)

| ENSO phase | Test months | Mean actual `deficit_pct_next` | Mean SVR prediction | Mean `deficit_pct` (current) |
|------------|------------:|-------------------:|--------------:|--------------:|
| El Niño | 12 | +55.8% | +41.8% | +62.0% |
| Neutral | 17 | -11.2% | -3.9% | -33.7% |
| La Niña | 6 | +28.2% | +23.5% | +43.6% |

(The three phase counts sum to 35. The test period contains the extreme Aug 2018 flood, so these small-n phase means are volatile.)

### 8.3 Lagged ONI vs deficit

Pearson r between the rebuilt ONI lagged 0-6 months and the deficit (n = 116; lags beyond 3 months use the full ENSO series):

| ONI lag (months) | vs `deficit_pct` | vs `deficit_pct_next` |
|:---:|---:|---:|
| 0 | +0.238 | +0.279 |
| 1 | +0.260 | +0.289 |
| 2 | +0.276 | +0.296 |
| 3 | +0.290 | +0.297 |
| 4 | +0.297 | +0.294 |
| 5 | +0.298 | +0.275 |
| 6 | +0.281 | +0.249 |

The correlation is modestly positive (about +0.24 to +0.30) at **every** lag and the curve is **flat**: for `deficit_pct_next` the maximum is +0.297 at lag 3, but lags 1-4 are within 0.01 of it; for `deficit_pct` the maximum is +0.298 at lag 5. A "peak at lag 3" is therefore not a meaningful finding. ONI is highly persistent month to month and the data are autocorrelated, so the effective sample size is much smaller than 116 and no significance is claimed.

---

## 9. Dashboard

`streamlit run dashboard.py` opens the **HydroPulse-SVR | KRS Basin Risk Console** (Streamlit default address http://localhost:8501). It has **6 pages** plus an assistant:

| Page | Content |
|------|---------|
| Overview | KPI cards, actual vs predicted deficit over the full period (train/val portions are in-sample, labelled as such) |
| ENSO Analysis | ONI timeline, SOI distribution, ONI vs deficit scatter, phase frequency |
| Reservoir & Rainfall | 3-panel hydrology time series, rainfall vs inflow scatter, monthly climatology |
| Model Performance | Actual vs predicted, model comparison (read from `metrics.csv`), residuals over time |
| Deficit Prediction | What-if scenario predictor (below) |
| Risk Analysis | Month x year risk heatmap, deficit by ENSO phase, risk-category distribution, year-wise summaries |

Also: Light/Dark theme toggle, and a slide-out **AI assistant** that is a **rule-based, keyword-driven responder** over the loaded datasets and metrics (no external language model is called).

**Added in v1.3** (dashboard): an **Extended evaluation** section on the Model Performance page (confidence intervals, lead time, importance, intervals; read from the `models/*.csv` and `conformal.json` files at run time), **prediction ranges** (split-conformal 80% / 90% bands) on the Deficit Prediction page, **theme persistence** across reloads via the `?theme=dark|light` URL parameter, and **CSV downloads** of the tables. These need `python evaluation.py` to have been run; without its output files the dashboard shows a notice instead.

**What-if sliders** (ranges as defined in [dashboard.py](dashboard.py)):

| Input | Range |
|-------|-------|
| ONI (°C) | -2.5 to +2.5 |
| SOI | -20 to +20 |
| ONI lag-2, ONI lag-3 (°C) | -2.5 to +2.5 each |
| Rainfall (mm) | 0 to 600 |
| Inflow, Inflow lag-1 (MCM) | 0 to 3000 each |
| Storage % | 0 to 100 |
| Current deficit % | -250 to +100 |
| Calendar month | dropdown, Jan-Dec |

The page warns when the entered current deficit and inflow are inconsistent with the month's normal inflow. The predicted deficit is shown with this risk scale (`deficit_risk()`): Surplus (< 0%), Low (0-20%), Moderate (20-40%), High (40-60%), Severe (>= 60%). The assistant's operational-guidance text is generic and labelled in the dashboard as not an official KRS or Karnataka policy.

---

## 10. How to run

Run from the `05_Code/` folder. All input datasets are in [data/](data/) (paths are set in [config.py](config.py); sources in [data/SOURCES.md](data/SOURCES.md)).

```bash
pip install -r requirements.txt
python train_model.py        # rebuilds the dataset, tunes, evaluates, writes models/
python evaluation.py         # v1.3: CIs, rolling origin, lead time, importance, intervals (needs the saved model)
python -m unittest discover -s tests -v   # 14 tests
streamlit run dashboard.py
```

One-shot setup (creates `.venv` if missing, installs, trains, evaluates, tests, then prints the Streamlit command): `powershell -ExecutionPolicy Bypass -File .\run_all.ps1` on Windows, or `bash run_all.sh` elsewhere (add `-Lock` / `--lock` to install the exact versions in `requirements-lock.txt`).

Optional: `python data_pipeline.py` rebuilds only `models/master_data.csv`.

`train_model.py` writes `svr_model.pkl`, `scaler.pkl`, `master_data.csv`, `metrics.csv`, `ablation.csv` and `predictions.csv` into `models/`. `evaluation.py` (v1.3) adds `metrics_ci.csv`, `paired_tests.csv`, `rolling_origin.csv`, `lead_time.csv`, `feature_importance.csv`, `intervals.csv` and `conformal.json` (Section 4A).

**Environment this README was checked against:** Python 3.13.16, Streamlit 1.68.0, pandas 3.1.2, NumPy 2.5.5, scikit-learn 1.9.1, Plotly 7.2.0, joblib 1.6.0, SciPy 1.18.1. `requirements.txt` lists pandas, numpy, scikit-learn, streamlit (>=1.50), plotly, joblib and scipy (the unit tests import it; `evaluation.py` falls back to a normal approximation without it). `requirements-lock.txt` pins the exact versions above. [.streamlit/config.toml](.streamlit/config.toml) contains theme colors only (no server, port or headless settings).

---

## 11. Limitations

1. **Surrogate target.** No generation data; inflow deficit is not hydropower output (see the scope note).
2. **Small sample.** 81 pre-test and 35 test months. Differences among Linear, Ridge and SVR are far inside sampling noise, so no model ranking among them is established. With 95% bootstrap intervals every test R2 interval includes zero (Section 4A).
3. **One major El Niño event** (2015-16) in the window, so the ENSO relationship rests on very few independent events.
4. **Short leads only, and little skill beyond 1 month.** The main model is a 1-month forecast. The v1.3 lead-time analysis (3 and 6 months, Section 4A) found that no model clearly beats climatology beyond 1 month and that an ENSO gain is not demonstrated for the SVR at 1, 3 or 6 months. Seasonal leads beyond 6 months and event-aware validation remain untested.
5. **Clipped test target.** Test metrics are computed against the winsorized target (bounds from pre-test rows). Against the unclipped `deficit_pct_next_raw`, the SVR test RMSE is **64.68** (recomputed from `predictions.csv`), because the test period contains extreme flood months (raw test standard deviation 79.3 vs 61.4 clipped). This is a deliberate but stated limitation.
6. **Test scores slightly optimistic.** The hyper-parameter grid was widened once after test results had been seen, and the tuned epsilon (10) is still at the top edge of the grid (noisy target). CV RMSE (43.28) is a tuning score, not a performance estimate, because normals and clip bounds are not recomputed inside CV folds.
7. **Rebuilt ONI.** The source ONI was corrupt and was replaced by a trailing 3-month mean of `SST_Anomaly`. It is not the official NOAA ONI, and the phase labels use a simple ±0.5 threshold without NOAA's 5-consecutive-season rule.
8. **Confounded ENSO signal.** ENSO phase months cluster in particular years; hydrology features may already carry the signal.
9. **Single reservoir, single decade.** Results are specific to KRS and 2011-2020. KRS is regulated; releases and operations affect storage and outflow.
10. **Unverified external facts.** Hydropower capacities (4.8, 96, 200 MW) are reported figures not checked here. The 49.45 TMC maximum is the largest value in the WRI data.
11. **Prediction intervals under-cover.** The 80% and 90% split-conformal intervals cover 77% and 83% of the 35 test months, because calibration used only 24 out-of-sample residuals from 2016-2017; they are also wide (half-widths 49.6 and 56.6 points).
12. **Evaluation uncertainty.** Block-bootstrap CIs (block length 3) are probably too narrow at 3- and 6-month horizons, where forecast errors overlap; the nine ENSO-gain intervals are not adjusted for multiple comparisons; the model ranking differs between the single test split (Linear first) and the pooled rolling-origin evaluation (SVR first).

---

## 12. Future scope

- **Multi-reservoir pooling:** train on Harangi, Hemavathi and Kabini together with KRS, using Harangi/Hemavathi/Kabini data from the upstream `reservoir-water-level-forecasting` project, to gain sample size and more than one El Nino response.
- **Real generation data** (for example from the operating utility, KPCL) to validate the surrogate target.
- **ENSO-to-rainfall study over 1991-2020** (ENSO data already covers 1982-2024) to test the El Nino -> monsoon -> inflow chain directly, with more independent events than 2011-2020 contains.
- **Larger calibration sets for the prediction intervals** (more years of rolling-origin residuals, or pooled reservoirs) so the 80% / 90% intervals reach their nominal coverage.
- Event-aware validation (leave-one-El-Nino-event-out) and multiple-comparison control for the lead-time ENSO gains.
- Replace the rebuilt ONI with a verified official ONI series and apply NOAA's phase rule.

---

## 13. Revision history

- **v1.3 (current):** added the extended evaluation stage (`evaluation.py`): 95% moving-block bootstrap CIs, skill vs climatology, paired SVR tests (bootstrap and Diebold-Mariano), rolling-origin evaluation 2016-2020, lead times of 1, 3 and 6 months with per-horizon ENSO gain, permutation importance and split-conformal 80% / 90% prediction intervals; 14 unit tests in `tests/`; `MODEL_CARD.md`; figures in `figures/`; `requirements-lock.txt`, `run_all.ps1` and `run_all.sh`; dashboard additions (Extended evaluation section, prediction ranges, theme persistence via `?theme=`, CSV downloads). The model, data pipeline and main results are unchanged from v1.2. The new evidence is cautious: no clear SVR advantage, no demonstrated ENSO gain, no skill over climatology beyond 1 month.
- **v1.2:** removed leakage and consistency problems from the earlier pipeline: (1) 2016 (a validation year) in the monthly normals; (2) full-sample winsorization bounds; (3) a rainfall source switch from World Bank to WRI mid-series; (4) a corrupt source ONI column, now rebuilt as a trailing 3-month mean of `SST_Anomaly` (found by checking month-to-month jumps), with phases recomputed. Tuning now uses time-series CV on all pre-test rows with the scaler inside the Pipeline, an ENSO ablation was added, and `train_model.py` always rebuilds the dataset. These fixes **lowered the headline score**: the earlier published figures (R² 0.402 / RMSE 60.17 in the previous PROJECT.md; R² 0.29 / RMSE 65.5 in the first README) came from the pre-fix pipeline and were optimistic. They are superseded by the numbers above.
- **Dashboard fixes:** Overview ENSO-phase bug fixed; in-sample vs out-of-sample predictions labelled; model metrics read from `models/metrics.csv`; What-If presets fixed; SOI colours fixed; assistant answers no longer invent numbers; `streamlit>=1.50` set and `xgboost` removed in `requirements.txt`. All six pages ran without exceptions in a Streamlit AppTest run.
- v1.1 / v1.0: earlier prototypes (not reproducible with the current code).

---

## 14. Project structure

```
05_Code/
├── data/                Input datasets (ENSO, KRS WRI daily, World Bank rainfall); see data/SOURCES.md
├── config.py            Paths, split boundaries, TRAIN_YEARS, features, seed
├── data_pipeline.py     Load, rebuild ONI, merge, features, target, winsorization
├── train_model.py       GridSearchCV tuning, baselines, ablation, saving
├── evaluation.py        v1.3: CIs, paired tests, rolling origin, lead time, importance, intervals
├── dashboard.py         Streamlit console (6 pages + assistant)
├── tests/               test_pipeline.py: 14 unit tests (leakage controls, evaluation helpers, output schemas)
├── requirements.txt     Dependencies (flexible versions)
├── requirements-lock.txt  Exact versions of the checked environment
├── run_all.ps1, run_all.sh  One-shot setup, train, evaluate, test
├── .streamlit/config.toml   Theme only
├── README.md            This file
├── MODEL_CARD.md        One-page model card
├── figures/             v1.3 poster/paper PNGs: metrics_ci, lead_time_r2, enso_gain, feature_importance,
│                        rolling_origin, model_comparison, oni_timeline
└── models/              Generated outputs
    ├── svr_model.pkl, scaler.pkl
    ├── master_data.csv  (116 x 29)
    ├── predictions.csv  (116 x 11; train/val in-sample, test out-of-sample)
    ├── metrics.csv      (test-set comparison)
    ├── ablation.csv     (ENSO ablation)
    ├── metrics_ci.csv, paired_tests.csv, rolling_origin.csv, lead_time.csv,
    │   feature_importance.csv, intervals.csv, conformal.json   (written by evaluation.py)
    └── EVALUATION_SUMMARY.md   (hand-written digest of the evaluation files)
```

Related documents: [MODEL_CARD.md](MODEL_CARD.md), [models/EVALUATION_SUMMARY.md](models/EVALUATION_SUMMARY.md). Report, paper, slides and poster are in the sibling `03_`-`07_` folders of the repository.

*College machine-learning project. Code and generated artifacts are in this repository; all numbers above come from `models/*.csv` or were recomputed from them.*
