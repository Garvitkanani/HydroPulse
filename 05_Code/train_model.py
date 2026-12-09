# train_model.py  --  HydroPulse-SVR: Model training and evaluation
#
# Trains SVR (RBF) and three baseline models on the master dataset.
# Uses strict chronological train/validation/test split -- no data leakage.
# Saves model, scaler, metrics, and predictions to models/.
#
# Run:  python train_model.py

import os
import warnings
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore")

from config import (
    FEATURE_COLS, TARGET_COL, TRAIN_END, VAL_END, RANDOM_STATE,
    SVR_MODEL_PATH, SCALER_PATH, METRICS_PATH, MODELS_DIR,
    DATA_OUT_PATH, PRED_PATH,
)

ENSO_FEATURES = ["ONI", "SOI", "ONI_lag2", "ONI_lag3"]
ABLATION_PATH = os.path.join(MODELS_DIR, "ablation.csv")


# ---------------------------------------------------------------------------
# METRICS HELPER
# ---------------------------------------------------------------------------
def compute_metrics(y_true, y_pred, name):
    """Return a dict of evaluation metrics for a model."""
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae  = float(mean_absolute_error(y_true, y_pred))
    r2   = float(r2_score(y_true, y_pred))
    mbe  = float(np.mean(y_pred - y_true))
    w10  = float(np.mean(np.abs(y_pred - y_true) <= 10))
    w20  = float(np.mean(np.abs(y_pred - y_true) <= 20))
    return {
        "model":        name,
        "RMSE":         round(rmse, 2),
        "MAE":          round(mae,  2),
        "R2":           round(r2,   3),
        "MBE":          round(mbe,  2),
        "within_10pct": round(w10,  3),
        "within_20pct": round(w20,  3),
    }


# ---------------------------------------------------------------------------
# CHRONOLOGICAL DATA SPLIT
# ---------------------------------------------------------------------------
def split_data(df):
    """
    Split dataset into train / validation / test sets chronologically.
    Periods:
        Train : Apr 2011 -- Dec 2015  (~57 samples)
        Val   : Jan 2016 -- Dec 2017  (~24 samples)
        Test  : Jan 2018 -- Nov 2020  (~35 samples)
    """
    df = df.sort_values("date").reset_index(drop=True)
    df["ym_str"] = df["date"].dt.to_period("M").astype(str)

    train_mask = df["ym_str"] <= TRAIN_END
    val_mask   = (df["ym_str"] > TRAIN_END) & (df["ym_str"] <= VAL_END)
    test_mask  = df["ym_str"] > VAL_END

    X = df[FEATURE_COLS]
    y = df[TARGET_COL]

    X_train, y_train = X[train_mask], y[train_mask]
    X_val,   y_val   = X[val_mask],   y[val_mask]
    X_test,  y_test  = X[test_mask],  y[test_mask]

    print("[Split] Train: %d rows | Val: %d rows | Test: %d rows"
          % (train_mask.sum(), val_mask.sum(), test_mask.sum()))
    print("  Train: %s to %s" % (df.loc[train_mask, "date"].min().strftime("%Y-%m"),
                                  df.loc[train_mask, "date"].max().strftime("%Y-%m")))
    print("  Val  : %s to %s" % (df.loc[val_mask, "date"].min().strftime("%Y-%m"),
                                  df.loc[val_mask, "date"].max().strftime("%Y-%m")))
    print("  Test : %s to %s" % (df.loc[test_mask, "date"].min().strftime("%Y-%m"),
                                  df.loc[test_mask, "date"].max().strftime("%Y-%m")))

    return X_train, X_val, X_test, y_train, y_val, y_test, df


# ---------------------------------------------------------------------------
# SCALER  (fit on pre-test data only -- train + validation, never the test set)
# ---------------------------------------------------------------------------
def fit_scaler(X_train):
    scaler = StandardScaler()
    scaler.fit(X_train)
    return scaler


# ---------------------------------------------------------------------------
# SVR WITH GRID SEARCH
# ---------------------------------------------------------------------------
def train_svr(X_pre_test, y_pre_test):
    """
    Tune SVR-RBF with GridSearchCV on ALL pre-test data (train + validation).
    Cross-validation uses TimeSeriesSplit (4 folds, gap=1 month). The scaler sits
    inside a Pipeline, so it is re-fit on each CV training fold only -- the held-out
    fold never influences the scaling. The test set is never touched here.
    Returns (best_params, cv_rmse).
    """
    print("\n[SVR] Running GridSearchCV on pre-test data (%d rows) ..." % len(X_pre_test))

    pipe = Pipeline([("scale", StandardScaler()), ("svr", SVR(kernel="rbf"))])
    param_grid = {
        "svr__C":       [10, 50, 100, 200, 500],
        "svr__epsilon": [0.5, 1.0, 2.0, 5.0, 10.0],
        "svr__gamma":   [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, "scale"],
    }
    gs = GridSearchCV(
        pipe,
        param_grid,
        cv=TimeSeriesSplit(n_splits=4, gap=1),
        scoring="neg_root_mean_squared_error",
        n_jobs=1,
        verbose=0,
    )
    gs.fit(X_pre_test, y_pre_test)

    best = {k.split("__", 1)[1]: v for k, v in gs.best_params_.items()}
    cv_rmse = -gs.best_score_
    print("  Best params: C=%(C)s, epsilon=%(epsilon)s, gamma=%(gamma)s" % best)
    print("  CV RMSE: %.2f%%" % cv_rmse)
    return best, cv_rmse


# ---------------------------------------------------------------------------
# BASELINE MODELS
# ---------------------------------------------------------------------------
def train_baselines(X_train_sc, y_train):
    """Train three baseline models for comparison with SVR."""
    models = {
        "LinearRegression": LinearRegression(),
        "Ridge":            Ridge(alpha=1.0),
        "RandomForest":     RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE),
    }
    fitted = {}
    print("\n[Baselines] Training ...")
    for name, m in models.items():
        m.fit(X_train_sc, y_train)
        fitted[name] = m
        print("  %s trained." % name)
    return fitted


# ---------------------------------------------------------------------------
# MAIN: TRAIN + EVALUATE + SAVE
# ---------------------------------------------------------------------------
def train_and_evaluate():
    print("=" * 60)
    print("  HydroPulse-SVR  |  Model Training")
    print("=" * 60)

    # Always rebuild the dataset: a cached master_data.csv would silently hide
    # any change to the pipeline (normals, clipping, features).
    from data_pipeline import build_master_dataset
    df = build_master_dataset()

    # Add calendar_month if missing (needed for persistence baseline)
    df["calendar_month"] = df["date"].dt.month

    # ---- Split ----
    X_train, X_val, X_test, y_train, y_val, y_test, df = split_data(df)

    # ---- Pre-test Historical Training Set (Train + Val: 2011 to 2017) ----
    # Hyperparameters are tuned with time-series CV on ALL pre-test data, then the
    # final estimator is refit on the same data and evaluated once on the test set.
    X_train_val = pd.concat([X_train, X_val], axis=0)
    y_train_val = pd.concat([y_train, y_val], axis=0)

    scaler         = fit_scaler(X_train_val)
    X_val_sc       = scaler.transform(X_val)
    X_train_val_sc = scaler.transform(X_train_val)
    X_test_sc      = scaler.transform(X_test)

    # ---- Hyperparameter Search (pre-test data only) ----
    best_params, cv_rmse = train_svr(X_train_val, y_train_val)

    # ---- Refit Final SVR on Pre-Test Data (Apr 2011 - Dec 2017) ----
    svr_model = SVR(kernel="rbf", **best_params)
    svr_model.fit(X_train_val_sc, y_train_val)
    svr_val_pred  = svr_model.predict(X_val_sc)
    svr_test_pred = svr_model.predict(X_test_sc)

    # ---- Train Baselines on Pre-Test Data ----
    baselines = train_baselines(X_train_val_sc, y_train_val)

    # ---- Evaluate on TEST SET ----
    print("\n" + "=" * 60)
    print("  TEST SET RESULTS  (Jan 2018 - Nov 2020, n=%d)" % len(y_test))
    print("=" * 60)
    print()

    all_metrics = []

    # SVR
    m_svr = compute_metrics(y_test.values, svr_test_pred, "SVR-RBF")
    all_metrics.append(m_svr)
    print("SVR-RBF (proposed)    RMSE=%.2f%%  MAE=%.2f%%  R2=%.3f"
          % (m_svr["RMSE"], m_svr["MAE"], m_svr["R2"]))

    # Baselines
    for name, model in baselines.items():
        pred = model.predict(X_test_sc)
        m    = compute_metrics(y_test.values, pred, name)
        all_metrics.append(m)
        print("%-22s RMSE=%.2f%%  MAE=%.2f%%  R2=%.3f"
              % (name, m["RMSE"], m["MAE"], m["R2"]))

    # Persistence baseline  (predict next month = current month deficit)
    test_mask    = df["ym_str"] > VAL_END
    persist_pred = df.loc[test_mask, "deficit_pct"].values
    assert len(persist_pred) == len(y_test), "persistence / test length mismatch"
    m_p = compute_metrics(y_test.values, persist_pred, "Persistence (naive)")
    all_metrics.append(m_p)
    print("%-22s RMSE=%.2f%%  MAE=%.2f%%  R2=%.3f"
          % (m_p["model"], m_p["RMSE"], m_p["MAE"], m_p["R2"]))

    # ---- ENSO ablation: does the climate signal add skill? ----
    # Same tuned hyper-parameters, same split, ENSO features removed.
    keep = [c for c in FEATURE_COLS if c not in ENSO_FEATURES]
    sc_na = StandardScaler().fit(X_train_val[keep])
    svr_na = SVR(kernel="rbf", **best_params).fit(sc_na.transform(X_train_val[keep]), y_train_val)
    lin_na = LinearRegression().fit(sc_na.transform(X_train_val[keep]), y_train_val)
    lin_full = baselines["LinearRegression"]
    abl = [
        compute_metrics(y_test.values, svr_test_pred, "SVR-RBF  (with ENSO)"),
        compute_metrics(y_test.values, svr_na.predict(sc_na.transform(X_test[keep])), "SVR-RBF  (no ENSO)"),
        compute_metrics(y_test.values, lin_full.predict(X_test_sc), "Linear (with ENSO)"),
        compute_metrics(y_test.values, lin_na.predict(sc_na.transform(X_test[keep])), "Linear (no ENSO)"),
    ]
    pd.DataFrame(abl).to_csv(ABLATION_PATH, index=False)
    print("\n[Ablation] ENSO features removed (%s):" % ", ".join(ENSO_FEATURES))
    for a in abl:
        print("  %-22s RMSE=%.2f%%  R2=%.3f" % (a["model"], a["RMSE"], a["R2"]))
    print("[Saved] Ablation    -> %s" % ABLATION_PATH)

    # ---- Honest comparison note ----
    metrics_df = pd.DataFrame(all_metrics)
    best_row   = metrics_df.sort_values("RMSE").iloc[0]
    if best_row["model"] != "SVR-RBF":
        print("\nNote: %s achieves lower RMSE than SVR-RBF on the test set." % best_row["model"])
        print("      With only ~81 pre-test samples, simple models can be competitive.")

    print()

    # ---- Save metrics ----
    metrics_df.to_csv(METRICS_PATH, index=False)
    print("[Saved] Metrics     -> %s" % METRICS_PATH)

    # ---- Save SVR model + scaler ----
    joblib.dump(svr_model, SVR_MODEL_PATH)
    joblib.dump(scaler,    SCALER_PATH)
    print("[Saved] SVR model   -> %s" % SVR_MODEL_PATH)
    print("[Saved] Scaler      -> %s" % SCALER_PATH)

    # ---- Attach split labels and predictions to df for dashboard ----
    df = df.copy()
    df["split"] = "train"
    df.loc[(df["ym_str"] > TRAIN_END) & (df["ym_str"] <= VAL_END), "split"] = "val"
    df.loc[df["ym_str"] > VAL_END, "split"] = "test"

    # Generate SVR predictions for all splits (for dashboard charts)
    train_mask_bool = df["ym_str"] <= TRAIN_END
    val_mask_bool   = (df["ym_str"] > TRAIN_END) & (df["ym_str"] <= VAL_END)
    test_mask_bool  = df["ym_str"] > VAL_END

    df["svr_pred"] = np.nan
    df.loc[train_mask_bool, "svr_pred"] = svr_model.predict(
        scaler.transform(df.loc[train_mask_bool, FEATURE_COLS])
    )
    df.loc[val_mask_bool,  "svr_pred"] = svr_val_pred
    df.loc[test_mask_bool, "svr_pred"] = svr_test_pred

    # NOTE: 'train' and 'val' predictions are in-sample for the final model (it is
    # refit on train+val). Only 'test' is out-of-sample.
    save_cols = ["date", "ONI", "ENSO_Phase", "inflow_mcm", "storage_pct_frl",
                 "rainfall_mm", "deficit_pct", TARGET_COL, TARGET_COL + "_raw",
                 "svr_pred", "split"]
    df[save_cols].to_csv(PRED_PATH, index=False)
    print("[Saved] Predictions -> %s" % PRED_PATH)

    print("\n[Done] Training complete. Run:  streamlit run dashboard.py")
    return df, metrics_df


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    train_and_evaluate()
