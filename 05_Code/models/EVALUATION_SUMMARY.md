# HydroPulse-SVR: evaluation summary
Source: `evaluation.py` (seed 42, about 40 s). All numbers come from the CSV/JSON files in this folder.
Test = origins Jan 2018 - Nov 2020 (n = 35). CIs are 95% moving-block bootstrap (block 3, 2000 resamples).
Targets are the clipped targets used in the main run. Metrics are in percentage points of deficit.
## 1. Test accuracy with uncertainty (`metrics_ci.csv`)
| Model | RMSE [95% CI] | R2 [95% CI] | Skill vs climatology [95% CI] |
|---|---|---|---|
| SVR-RBF | 49.6 [37.7, 62.2] | 0.329 [-0.094, 0.546] | 0.386 [0.032, 0.654] |
| Linear | 47.8 [38.4, 58.7] | 0.376 [-0.041, 0.568] | 0.430 [0.122, 0.650] |
| Ridge | 48.3 [38.7, 59.6] | 0.362 [-0.078, 0.563] | 0.416 [0.100, 0.644] |
| Random forest | 53.2 [41.8, 65.3] | 0.228 [-0.131, 0.382] | 0.294 [-0.050, 0.564] |
| Persistence | 67.0 [41.9, 94.2] | -0.225 [-1.681, 0.473] | -0.120 [-1.309, 0.600] |
| Climatology (0) | 63.3 [56.2, 71.0] | -0.094 | 0 |
Every R2 interval includes zero. Only Linear, Ridge and SVR have skill intervals that stay above zero. "Climatology" is the training-period normal (deficit = 0).

## 2. Is the SVR different from the others? (`paired_tests.csv`)
Squared-error difference, SVR minus other (negative favours SVR); Diebold-Mariano with Harvey correction.
- vs Linear: +174 [-210, 628], DM p = 0.48. vs Ridge: +120 [-217, 506], p = 0.55.
- vs Random forest: -369 [-1308, 624], p = 0.54.
- vs Persistence: -2027 [-5242, -106], p = 0.13. The bootstrap interval excludes zero and the DM test does not.
  This is the only borderline case, so call it "suggestive", not demonstrated.
Conclusion: no SVR vs Linear/Ridge/RF difference is demonstrated at n = 35.
## 3. Rolling origin, test years 2016-2020 (`rolling_origin.csv`)
Pooled over 59 out-of-sample months: SVR RMSE 48.7 / R2 0.240; Ridge 50.9 / 0.169; RF 51.8 / 0.139;
Linear 52.2 / 0.125; Persistence 59.7 / -0.145; Climatology 63.2 / -0.281.
Here the SVR ranks first, the reverse of the single test split (Linear first). Per-year R2 is very unstable
(2016: SVR -2.12, Linear -8.05, because 2016 deficits barely vary). Treat the ranking as unsettled.

## 4. Does ENSO help at 3 and 6 months? (`lead_time.csv`, horizons fixed in advance)
Gain = R2(full) - R2(no ENSO), same tuned hyper-parameters, 95% CI.
| h | n | SVR gain | Linear gain | SVR R2 full | Linear R2 full | Linear ENSO-only R2 |
|---|---|---|---|---|---|---|
| 1 | 35 | -0.000 [-0.071, 0.082] | +0.016 [-0.038, 0.089] | 0.328 | 0.370 | 0.083 |
| 3 | 33 | +0.034 [-0.050, 0.132] | +0.118 [0.019, 0.276] | -0.010 | -0.158 | 0.118 |
| 6 | 30 | -0.045 [-0.436, 0.244] | +0.112 [-0.103, 0.440] | 0.012 | -0.116 | -0.038 |
- SVR: ENSO gain is not demonstrated at any horizon (all intervals include zero).
- Linear at 3 months is the one interval that excludes zero. Read it cautiously. It is one of nine unadjusted
  gain intervals. The full Linear model there is worse than climatology (R2 -0.158), so ENSO only makes a poor
  model less poor. The ENSO-only Linear model has R2 0.118 and skill 0.171 [-0.163, 0.461], also not shown to beat climatology.
- Beyond 1 month no model clearly beats climatology: at h = 3 and 6, SVR skill is 0.050 [-0.420, 0.452] and
  0.093 [-0.442, 0.531]. Forecast skill collapses with lead time, and ENSO does not rescue it.
- Persistence is far worse than climatology at h = 3 and 6 (R2 -1.79, -3.06). Retuning the no-ENSO SVR (extra rows) changes the SVR gain to +0.016 (h3) and +0.055 (h6), still not demonstrated.
- Block length 3 is short for h = 3 and 6, where forecast errors overlap, so these CIs are probably too narrow.

## 5. Which features matter? (`feature_importance.csv`, saved SVR, 30 repeats)
Increase in RMSE when permuted (mean +/- sd): `deficit_pct` 7.84 +/- 3.55, `month_cos` 0.96 +/- 0.41,
`inflow_mcm` 0.57 +/- 1.49, `inflow_lag1_mcm` 0.38 +/- 0.19. Everything else is within noise.
Groups: inflow memory 15.98 +/- 4.34; ENSO 1.00 +/- 1.27; seasonal 0.93 +/- 0.34; storage/rain -0.81 +/- 1.16.
The SVR leans on the current deficit and inflow memory. ENSO contributes little, consistent with the ablation.
## 6. Prediction intervals (`intervals.csv`, `conformal.json`)
Split conformal, calibrated on 24 out-of-sample residuals from the 2016 and 2017 rolling folds.
Half-widths: 80% = 49.6 points, 90% = 56.6 points. These are very wide against a target SD of about 61.
Test coverage: 77.1% (nominal 80%) and 82.9% (nominal 90%), n = 35. Both fall short, and the 90% interval is
under-covered by about 7 points. With 35 months and autocorrelation, a gap this size is within sampling noise but
points to mild under-coverage. Calibration used only two years, which differ from the 2018 flood regime.
## Caveats
- h = 1 in `lead_time.csv` trains on 80 rows (target month <= Dec 2017, as pre-registered), the main run on 81.
  R2 matches `metrics.csv` / `ablation.csv` within 0.010; RMSE within 0.38. Using 81 rows reproduces Linear exactly.
- 35 months, one El Nino event, one reservoir. The main run's grid was widened once after seeing test results.
