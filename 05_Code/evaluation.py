# evaluation.py  --  HydroPulse-SVR: uncertainty, robustness and lead-time evaluation
#
# Adds, WITHOUT touching train_model.py / data_pipeline.py / config.py:
#   metrics_ci.csv        test metrics + 95% moving-block-bootstrap CIs, skill vs climatology
#   paired_tests.csv      SVR vs Linear / Ridge / RF / Persistence (bootstrap CI + Diebold-Mariano)
#   rolling_origin.csv    expanding-window evaluation, test years 2016-2020
#   lead_time.csv         h = 1, 3, 6 months (pre-registered), ENSO ablation per horizon
#   feature_importance.csv  permutation importance of the saved final SVR on the 35 test months
#   intervals.csv, conformal.json   split-conformal intervals (80% / 90%)
#
# Protocol note (applies to every table): targets are the CLIPPED targets, as in the main
# run -- bounds are the 2nd/98th percentiles of the TRAINING targets only (main run: the 81
# pre-test rows; rolling origin / lead time: that fold's / horizon's training targets). The
# persistence forecast uses the unclipped current deficit, exactly as in train_model.py.
#
# Run:  python -X utf8 evaluation.py        (about 1-2 minutes, seed 42)

import contextlib
import io
import json
import math
import os
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

warnings.filterwarnings("ignore")

import config
import data_pipeline as dp
import train_model as tm

SEED = config.RANDOM_STATE
FEATURES = config.FEATURE_COLS
TARGET = config.TARGET_COL
ENSO_FEATURES = tm.ENSO_FEATURES                       # ONI, SOI, ONI_lag2, ONI_lag3
NO_ENSO = [c for c in FEATURES if c not in ENSO_FEATURES]
ENSO_ONLY = ["ONI", "SOI", "ONI_lag2", "ONI_lag3", "month_sin", "month_cos"]
GROUPS = {
    "ENSO": ["ONI", "SOI", "ONI_lag2", "ONI_lag3"],
    "inflow_memory": ["inflow_mcm", "inflow_lag1_mcm", "deficit_pct"],
    "storage_rain": ["storage_pct_frl", "rainfall_mm"],
    "seasonal": ["month_sin", "month_cos"],
}
HORIZONS = (1, 3, 6)                                   # fixed, pre-registered
N_BOOT, BLOCK = 2000, 3
# Same grid as train_model.train_svr (the grid is hard-wired inside that function).
GRID = {
    "svr__C": [10, 50, 100, 200, 500],
    "svr__epsilon": [0.5, 1.0, 2.0, 5.0, 10.0],
    "svr__gamma": [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, "scale"],
}
CLIM = "Climatology"
MODEL_ORDER = ["SVR-RBF", "LinearRegression", "Ridge", "RandomForest", "Persistence (naive)", CLIM]
CI_LEVEL = (2.5, 97.5)


# ---------------------------------------------------------------------------
# small utilities
# ---------------------------------------------------------------------------
def quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


def out_path(name):
    return os.path.join(config.MODELS_DIR, name)


def save_csv(df, name):
    df.to_csv(out_path(name), index=False, encoding="utf-8")
    print("[Saved] %s  (%d rows)" % (name, len(df)))


def mbb_indices(n, block, n_boot, seed):
    """Moving-block bootstrap: (n_boot, n) indices; overlapping blocks of `block` months."""
    rng = np.random.default_rng(seed)
    n_blocks = math.ceil(n / block)
    starts = rng.integers(0, n - block + 1, size=(n_boot, n_blocks))
    return (starts[:, :, None] + np.arange(block)).reshape(n_boot, -1)[:, :n]


def metric_set(y, p):
    """RMSE/MAE/R2/MSE along the last axis (works for 1-D data and (B, n) resamples)."""
    e = y - p
    mse = np.mean(e ** 2, axis=-1)
    sst = np.sum((y - y.mean(axis=-1, keepdims=True)) ** 2, axis=-1)
    return {"MSE": mse, "RMSE": np.sqrt(mse), "MAE": np.mean(np.abs(e), axis=-1),
            "R2": 1 - np.sum(e ** 2, axis=-1) / sst}


def ci(a):
    lo, hi = np.percentile(a, CI_LEVEL)
    return float(lo), float(hi)


def summarize(y, preds, idx):
    """One row per model: point metrics + percentile bootstrap CIs + skill vs climatology."""
    y = np.asarray(y, float)
    clim_pt = np.mean(y ** 2)
    clim_bt = np.mean(y[idx] ** 2, axis=-1)
    rows = []
    for name, p in preds.items():
        p = np.asarray(p, float)
        pt, bt = metric_set(y, p), metric_set(y[idx], p[idx])
        row = {"model": name, "n": len(y)}
        for m in ("RMSE", "MAE", "R2"):
            row[m] = float(pt[m])
            row[m + "_lo"], row[m + "_hi"] = ci(bt[m])
        row["skill_vs_climatology"] = float(1 - pt["MSE"] / clim_pt)
        row["skill_vs_climatology_lo"], row["skill_vs_climatology_hi"] = ci(1 - bt["MSE"] / clim_bt)
        rows.append(row)
    return pd.DataFrame(rows)


def p_value(stat, df):
    """Two-sided p-value: Student t if scipy is installed, else the normal approximation."""
    try:
        from scipy import stats
        return float(2 * stats.t.sf(abs(stat), df))
    except ImportError:
        return float(1 - math.erf(abs(stat) / math.sqrt(2)))


def dm_test(e1, e2, h=1):
    """Diebold-Mariano test, squared-error loss, Harvey-Leybourne-Newbold small-sample correction.
    Returns (statistic, two-sided p). Negative statistic => model 1 has the smaller loss."""
    d = np.asarray(e1, float) ** 2 - np.asarray(e2, float) ** 2
    n, dbar = len(d), d.mean()
    c = d - dbar
    gamma = [np.mean(c[k:] * c[:n - k]) for k in range(h)]
    var = (gamma[0] + 2 * sum(gamma[1:])) / n
    dm = dbar / math.sqrt(var)
    stat = dm * math.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return float(stat), p_value(stat, n - 1)


def conformal_half_width(abs_res, level):
    """Split-conformal half-width: the ceil((n+1)*level)-th smallest absolute residual."""
    r = np.sort(np.asarray(abs_res, float))
    k = math.ceil((len(r) + 1) * level)
    return float("inf") if k > len(r) else float(r[k - 1])


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
def build_frame():
    """120-row monthly frame (Jan 2011 - Dec 2020) before any dropna, via data_pipeline."""
    enso, res, wb = quiet(dp.load_enso), quiet(dp.load_reservoir), quiet(dp.load_wb_rainfall)
    fr = quiet(dp.merge_all, enso, res, wb)
    fr = quiet(dp.engineer_features, fr)
    fr = quiet(dp.build_target, fr)
    assert len(fr) == 120 and (np.diff(fr["YM"].astype("int64")) == 1).all()
    fr["t"] = np.arange(len(fr))                       # month index: 0 = Jan 2011
    return fr


def tune_svr(X, y, gap, n_splits=4):
    """GridSearchCV(Pipeline(scaler, SVR)) with TimeSeriesSplit(n_splits, gap)."""
    pipe = Pipeline([("scale", StandardScaler()), ("svr", SVR(kernel="rbf"))])
    gs = GridSearchCV(pipe, GRID, cv=TimeSeriesSplit(n_splits=n_splits, gap=gap),
                      scoring="neg_root_mean_squared_error", n_jobs=1)
    gs.fit(X, y)
    return {k.split("__", 1)[1]: v for k, v in gs.best_params_.items()}


def fit_scaled(Xtr, Xte, cols):
    sc = StandardScaler().fit(Xtr[cols])
    return sc.transform(Xtr[cols]), sc.transform(Xte[cols])


def clip_to_train(ytr, yte):
    lo, hi = ytr.quantile(config.WINSOR_Q[0]), ytr.quantile(config.WINSOR_Q[1])
    return ytr.clip(lo, hi), yte.clip(lo, hi)


def params_str(p):
    return "C=%s,epsilon=%s,gamma=%s" % (p["C"], p["epsilon"], p["gamma"])


# ---------------------------------------------------------------------------
# 1 + 2. main test set: metrics with CIs, paired tests
# ---------------------------------------------------------------------------
def main_test_predictions():
    """Refit exactly as train_model does and return (y_test, preds dict, test frame, X_test)."""
    fr = build_frame()
    df = quiet(dp.clean_dataset, fr.copy())
    df["date"] = df["YM"].dt.to_timestamp()
    df["calendar_month"] = df["date"].dt.month
    Xtr, Xva, Xte, ytr, yva, yte, df = quiet(tm.split_data, df)
    Xpre, ypre = pd.concat([Xtr, Xva]), pd.concat([ytr, yva])
    assert (len(Xtr), len(Xva), len(Xte)) == (57, 24, 35)

    svr = joblib.load(config.SVR_MODEL_PATH)
    saved_scaler = joblib.load(config.SCALER_PATH)
    scaler = tm.fit_scaler(Xpre)
    assert np.allclose(scaler.mean_, saved_scaler.mean_) and np.allclose(scaler.scale_, saved_scaler.scale_), \
        "saved scaler differs from a scaler refit on the 81 pre-test rows"
    base = quiet(tm.train_baselines, scaler.transform(Xpre), ypre)
    Xte_sc = saved_scaler.transform(Xte)

    preds = {"SVR-RBF": svr.predict(Xte_sc)}
    for name in ("LinearRegression", "Ridge", "RandomForest"):
        preds[name] = base[name].predict(scaler.transform(Xte))
    test_mask = df["ym_str"] > config.VAL_END
    preds["Persistence (naive)"] = df.loc[test_mask, "deficit_pct"].values
    preds[CLIM] = np.zeros(len(yte))
    return yte.values.astype(float), preds, df.loc[test_mask], Xte, svr, saved_scaler, (Xpre, ypre)


def check_vs_metrics_csv(y, preds):
    ref = pd.read_csv(config.METRICS_PATH).set_index("model")
    for name in ref.index:
        m = tm.compute_metrics(y, preds[name], name)
        for c in ("RMSE", "MAE", "R2"):
            assert abs(m[c] - ref.loc[name, c]) <= 0.01, \
                "%s %s: recomputed %.3f vs metrics.csv %.3f" % (name, c, m[c], ref.loc[name, c])
    print("[Check] point estimates reproduce models/metrics.csv (tol 0.01) for %s" % ", ".join(ref.index))


def run_main_tables(y, preds):
    idx = mbb_indices(len(y), BLOCK, N_BOOT, SEED)
    mci = summarize(y, {k: preds[k] for k in MODEL_ORDER}, idx)
    save_csv(mci, "metrics_ci.csv")
    print(mci.round(3).to_string(index=False))

    e = {k: y - preds[k] for k in preds}
    rows = []
    for other in ("LinearRegression", "Ridge", "RandomForest", "Persistence (naive)"):
        d = e["SVR-RBF"] ** 2 - e[other] ** 2
        lo, hi = ci(d[idx].mean(axis=-1))
        stat, p = dm_test(e["SVR-RBF"], e[other], h=1)
        rows.append({"comparison": "SVR-RBF vs " + other, "n": len(y),
                     "mean_sq_err_diff": float(d.mean()), "ci_lo": lo, "ci_hi": hi,
                     "dm_stat": stat, "dm_p": p})
    pt = pd.DataFrame(rows)
    save_csv(pt, "paired_tests.csv")
    print(pt.round(4).to_string(index=False))
    return mci, pt


# ---------------------------------------------------------------------------
# 3. rolling-origin evaluation
# ---------------------------------------------------------------------------
def rolling_origin(fr):
    """Expanding window. Fold Y: train on origins <= Nov (Y-1) (their target month is <= Dec
    Y-1), test on origins in year Y. SVR re-tuned inside the fold, scaler and clip bounds from
    the fold's training rows only. Returns (summary frame, out-of-sample prediction frame)."""
    use = fr.dropna(subset=FEATURES + [TARGET]).reset_index(drop=True)
    preds_all = []
    for Y in range(2016, 2021):
        tr = use[use["YM"] <= pd.Period("%d-11" % (Y - 1), "M")]
        te = use[use["YM"].dt.year == Y]
        ytr, yte = clip_to_train(tr[TARGET], te[TARGET])
        n_splits = 4 if len(tr) >= 40 else 3
        best = tune_svr(tr[FEATURES], ytr, gap=1, n_splits=n_splits)
        Xtr_sc, Xte_sc = fit_scaled(tr, te, FEATURES)
        p = {"SVR-RBF": SVR(kernel="rbf", **best).fit(Xtr_sc, ytr).predict(Xte_sc),
             "LinearRegression": LinearRegression().fit(Xtr_sc, ytr).predict(Xte_sc),
             "Ridge": Ridge(alpha=1.0).fit(Xtr_sc, ytr).predict(Xte_sc),
             "RandomForest": RandomForestRegressor(n_estimators=100, random_state=SEED)
                             .fit(Xtr_sc, ytr).predict(Xte_sc),
             "Persistence (naive)": te["deficit_pct"].values,
             CLIM: np.zeros(len(te))}
        f = pd.DataFrame({"fold": Y, "date": te["YM"].dt.to_timestamp().values,
                          "y_true": yte.values, "svr_params": params_str(best)})
        for k in MODEL_ORDER:
            f[k] = p[k]
        preds_all.append(f)
        print("  fold %d: train n=%d, test n=%d, SVR %s" % (Y, len(tr), len(te), params_str(best)))
    preds = pd.concat(preds_all, ignore_index=True)

    rows = []
    for fold, g in list(preds.groupby("fold")) + [("pooled", preds)]:
        for k in MODEL_ORDER:
            m = metric_set(g["y_true"].values, g[k].values)
            rows.append({"fold": fold, "model": k, "n": len(g), "RMSE": float(m["RMSE"]),
                         "MAE": float(m["MAE"]), "R2": float(m["R2"]),
                         "svr_params": g["svr_params"].iloc[0] if (k == "SVR-RBF" and fold != "pooled") else ""})
    return pd.DataFrame(rows), preds


# ---------------------------------------------------------------------------
# 4. lead time
# ---------------------------------------------------------------------------
def lead_time(fr):
    rows, gains = [], []
    for h in HORIZONS:
        d = fr.copy()
        d["target_h"] = d["deficit_pct"].shift(-h)
        ok = d[FEATURES].notna().all(axis=1) & d["target_h"].notna()
        # month index: 83 = Dec 2017, 84 = Jan 2018, 119 = Dec 2020
        tr = d[ok & (d["t"] + h <= 83)]
        te = d[ok & (d["t"] >= 84) & (d["t"] + h <= 119)]
        assert len(te) == 36 - h
        ytr, yte = clip_to_train(tr["target_h"], te["target_h"])
        y = yte.values.astype(float)
        idx = mbb_indices(len(y), BLOCK, N_BOOT, SEED)

        best = tune_svr(tr[FEATURES], ytr, gap=h)
        best_ne = tune_svr(tr[NO_ENSO], ytr, gap=h)
        print("  h=%d: train n=%d, test n=%d, SVR %s" % (h, len(tr), len(te), params_str(best)))

        def svr_pred(cols, params):
            a, b = fit_scaled(tr, te, cols)
            return SVR(kernel="rbf", **params).fit(a, ytr).predict(b)

        def lin_pred(cols):
            a, b = fit_scaled(tr, te, cols)
            return LinearRegression().fit(a, ytr).predict(b)

        p = {"SVR full": svr_pred(FEATURES, best),
             "SVR no-ENSO": svr_pred(NO_ENSO, best),
             "SVR no-ENSO (retuned)": svr_pred(NO_ENSO, best_ne),
             "Linear full": lin_pred(FEATURES),
             "Linear no-ENSO": lin_pred(NO_ENSO),
             "Linear ENSO-only": lin_pred(ENSO_ONLY),
             "Persistence": te["deficit_pct"].values,
             CLIM: np.zeros(len(te))}
        s = summarize(y, p, idx)
        s.insert(0, "horizon", h)
        s["svr_params"] = ""
        s.loc[s["model"] == "SVR full", "svr_params"] = params_str(best)
        s.loc[s["model"] == "SVR no-ENSO (retuned)", "svr_params"] = params_str(best_ne)
        rows.append(s)

        def r2b(name):
            return metric_set(y[idx], np.asarray(p[name])[idx])["R2"]

        g = {"horizon": h, "model": "ENSO_gain", "n": len(y)}
        for tag, full, noe in (("svr", "SVR full", "SVR no-ENSO"), ("linear", "Linear full", "Linear no-ENSO"),
                               ("svr_retuned", "SVR full", "SVR no-ENSO (retuned)")):
            pt = metric_set(y, np.asarray(p[full]))["R2"] - metric_set(y, np.asarray(p[noe]))["R2"]
            g["enso_gain_" + tag] = float(pt)
            g["enso_gain_%s_lo" % tag], g["enso_gain_%s_hi" % tag] = ci(r2b(full) - r2b(noe))
        gains.append(g)
    return pd.concat(rows + [pd.DataFrame(gains)], ignore_index=True)


def check_lead_time_h1(lt):
    """Acceptance check: h=1 lead-time numbers vs models/metrics.csv and models/ablation.csv."""
    h1 = lt[(lt["horizon"] == 1) & (lt["model"] != "ENSO_gain")].set_index("model")
    ref = pd.read_csv(config.METRICS_PATH).set_index("model")
    abl = pd.read_csv(os.path.join(config.MODELS_DIR, "ablation.csv")).set_index("model")
    pairs = [("SVR full", ref, "SVR-RBF"), ("Linear full", ref, "LinearRegression"),
             ("Persistence", ref, "Persistence (naive)"),
             ("SVR no-ENSO", abl, "SVR-RBF  (no ENSO)"), ("Linear no-ENSO", abl, "Linear (no ENSO)")]
    ok = True
    print("[Acceptance] lead_time h=1 vs models/metrics.csv / ablation.csv (n=%d)" % h1["n"].iloc[0])
    for mine, tab, theirs in pairs:
        dr2 = h1.loc[mine, "R2"] - tab.loc[theirs, "R2"]
        drm = h1.loc[mine, "RMSE"] - tab.loc[theirs, "RMSE"]
        flag = abs(dr2) <= 0.02
        ok &= flag
        print("  %-15s R2 %.3f vs %.3f (diff %+.3f) | RMSE %.2f vs %.2f (diff %+.2f)  %s"
              % (mine, h1.loc[mine, "R2"], tab.loc[theirs, "R2"], dr2, h1.loc[mine, "RMSE"],
                 tab.loc[theirs, "RMSE"], drm, "PASS" if flag else "FAIL"))
    return ok


# ---------------------------------------------------------------------------
# 5. permutation importance
# ---------------------------------------------------------------------------
def permutation_importance(svr, scaler, X, y, n_repeats=30):
    rng = np.random.default_rng(SEED)
    X, y = X.reset_index(drop=True), np.asarray(y, float)
    rmse = lambda Z: float(np.sqrt(np.mean((y - svr.predict(scaler.transform(Z))) ** 2)))
    base = rmse(X)
    rows = []
    for kind, items in (("feature", {c: [c] for c in FEATURES}), ("group", GROUPS)):
        for name, cols in items.items():
            inc = []
            for _ in range(n_repeats):
                Z = X.copy()
                perm = rng.permutation(len(X))                 # one shared permutation per group
                Z[cols] = X[cols].values[perm]
                inc.append(rmse(Z) - base)
            rows.append({"kind": kind, "name": name, "features": " ".join(cols),
                         "importance_mean": float(np.mean(inc)), "importance_std": float(np.std(inc, ddof=1)),
                         "n_repeats": n_repeats, "baseline_rmse": base})
    out = pd.DataFrame(rows)
    return pd.concat([out[out["kind"] == k].sort_values("importance_mean", ascending=False)
                      for k in ("feature", "group")], ignore_index=True)


# ---------------------------------------------------------------------------
# 6. split-conformal intervals
# ---------------------------------------------------------------------------
def conformal(roll_preds, y_test, svr_test_pred, dates):
    cal = roll_preds[roll_preds["fold"].isin([2016, 2017])]
    res = np.abs(cal["y_true"].values - cal["SVR-RBF"].values)
    out = pd.DataFrame({"date": pd.to_datetime(dates).strftime("%Y-%m"), "y_true": y_test, "svr_pred": svr_test_pred})
    info = {}
    for lev in (0.8, 0.9):
        hw = conformal_half_width(res, lev)
        tag = int(lev * 100)
        out["lo_%d" % tag], out["hi_%d" % tag] = svr_test_pred - hw, svr_test_pred + hw
        out["covered_%d" % tag] = (np.abs(y_test - svr_test_pred) <= hw).astype(int)
        info["level_%d_half_width" % tag] = hw
    info.update({"n_calibration": int(len(res)),
                 "calibration": "rolling-origin 2016-2017 out-of-sample residuals",
                 "test_coverage_80": float(out["covered_80"].mean()),
                 "test_coverage_90": float(out["covered_90"].mean())})
    ordered = {k: info[k] for k in ("level_80_half_width", "level_90_half_width", "n_calibration",
                                    "calibration", "test_coverage_80", "test_coverage_90")}
    return out, ordered


# ---------------------------------------------------------------------------
def main():
    print("=" * 60)
    print("  HydroPulse-SVR  |  Evaluation (seed %d)" % SEED)
    print("=" * 60)
    y, preds, test_df, Xte, svr, scaler, (Xpre, ypre) = main_test_predictions()
    print("[Main] test months: %d  (%s to %s)" % (len(y), test_df["ym_str"].min(), test_df["ym_str"].max()))
    check_vs_metrics_csv(y, preds)
    print("\n--- 1/2. metrics with moving-block bootstrap CIs, paired tests ---")
    run_main_tables(y, preds)

    fr = build_frame()
    # the SVR grid copied above must select the saved model's parameters on the 81 pre-test rows
    best81 = tune_svr(Xpre, ypre, gap=1)
    saved = svr.get_params()
    assert all(best81[k] == saved[k] for k in ("C", "epsilon", "gamma")), \
        "grid copy in evaluation.py disagrees with train_model: %s vs saved %s" % (best81, saved)
    print("[Check] evaluation grid re-selects the saved SVR parameters: %s" % params_str(best81))

    print("\n--- 3. rolling-origin evaluation (2016-2020) ---")
    ro, roll_preds = rolling_origin(fr)
    save_csv(ro, "rolling_origin.csv")
    print(ro[ro["fold"].astype(str) == "pooled"].round(3).to_string(index=False))

    print("\n--- 4. lead time h = 1, 3, 6 ---")
    lt = lead_time(fr)
    save_csv(lt, "lead_time.csv")
    show = lt[lt["model"] != "ENSO_gain"][["horizon", "model", "n", "RMSE", "R2", "R2_lo", "R2_hi",
                                           "skill_vs_climatology"]]
    print(show.round(3).to_string(index=False))
    print(lt[lt["model"] == "ENSO_gain"].dropna(axis=1, how="all").round(3).to_string(index=False))
    accepted = check_lead_time_h1(lt)

    print("\n--- 5. permutation importance (saved SVR, 35 test months) ---")
    fi = permutation_importance(svr, scaler, Xte, y)
    save_csv(fi, "feature_importance.csv")
    print(fi[["kind", "name", "importance_mean", "importance_std"]].round(3).to_string(index=False))

    print("\n--- 6. split-conformal intervals ---")
    iv, info = conformal(roll_preds, y, preds["SVR-RBF"], test_df["date"].values)
    save_csv(iv, "intervals.csv")
    with open(out_path("conformal.json"), "w", encoding="utf-8") as fh:
        json.dump(info, fh, indent=2)
    print("[Saved] conformal.json")
    print(json.dumps(info, indent=2))

    assert accepted, "lead_time h=1 does not reproduce metrics.csv / ablation.csv within 0.02 R2"
    print("\n[Done] evaluation complete.")


if __name__ == "__main__":
    main()
