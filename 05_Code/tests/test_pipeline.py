"""Leakage / reproducibility tests for HydroPulse-SVR. Standard-library unittest only.

Run from the project folder:
    .venv\\Scripts\\python.exe -X utf8 -m unittest discover -s tests -v
Heavy checks (i, j) read the CSVs written by evaluation.py instead of recomputing.
"""
import contextlib
import io
import json
import math
import os
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import config  # noqa: E402
import data_pipeline as dp  # noqa: E402
import train_model as tm  # noqa: E402

MODELS = config.MODELS_DIR


def quiet(fn, *a, **k):
    """Run a chatty pipeline function with stdout silenced."""
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


def build_frame(reservoir=None):
    """120-row monthly frame, before the dropna in clean_dataset."""
    res = reservoir if reservoir is not None else quiet(dp.load_reservoir)
    f = quiet(dp.merge_all, quiet(dp.load_enso), res, quiet(dp.load_wb_rainfall))
    f = quiet(dp.engineer_features, f)
    return quiet(dp.build_target, f)


FRAME = None
CLEAN = None


def setUpModule():
    global FRAME, CLEAN
    FRAME = build_frame()
    CLEAN = quiet(dp.clean_dataset, FRAME.copy())
    CLEAN["date"] = CLEAN["YM"].dt.to_timestamp()


class TestConfig(unittest.TestCase):
    def test_a_train_years_end_at_train_end(self):
        self.assertLessEqual(max(config.TRAIN_YEARS), int(config.TRAIN_END[:4]))


class TestTargetConstruction(unittest.TestCase):
    def test_b_normals_ignore_future_inflow(self):
        res = quiet(dp.load_reservoir)
        res2 = res.copy()
        late = res2["YM"] >= pd.Period("2018-01", "M")
        res2.loc[late, "inflow_mcm"] *= 5
        f2 = build_frame(res2)
        early = FRAME["YM"] < pd.Period("2018-01", "M")
        pd.testing.assert_series_equal(
            FRAME.loc[early, "normal_inflow_mcm"], f2.loc[early, "normal_inflow_mcm"])
        pd.testing.assert_series_equal(
            FRAME.loc[early, "deficit_pct"], f2.loc[early, "deficit_pct"])
        # sanity: the perturbation does reach later months
        self.assertFalse(np.allclose(FRAME.loc[~early, "deficit_pct"], f2.loc[~early, "deficit_pct"]))

    def test_c_clip_bounds_ignore_test_targets(self):
        pre = FRAME["YM"].astype(str) <= config.VAL_END
        for poison in (1000.0, -1000.0):
            f2 = FRAME.copy()
            f2.loc[~pre, config.TARGET_COL] = poison
            c2 = quiet(dp.clean_dataset, f2)
            pre2 = c2["YM"].astype(str) <= config.VAL_END
            pre1 = CLEAN["YM"].astype(str) <= config.VAL_END
            np.testing.assert_allclose(
                CLEAN.loc[pre1, config.TARGET_COL].values, c2.loc[pre2, config.TARGET_COL].values)
        raw = CLEAN.loc[pre1, config.TARGET_COL + "_raw"]
        lo, hi = raw.quantile(config.WINSOR_Q[0]), raw.quantile(config.WINSOR_Q[1])
        self.assertAlmostEqual(CLEAN[config.TARGET_COL].min(), lo)
        self.assertAlmostEqual(CLEAN[config.TARGET_COL].max(), hi)


class TestFeatures(unittest.TestCase):
    def test_d_oni_is_trailing(self):
        src = pd.read_csv(config.ENSO_PATH, parse_dates=["Date"])
        month = pd.Timestamp("2015-06-01")
        base = quiet(dp.load_enso).set_index("YM")["ONI"]
        src.loc[src["Date"] == month, "SST_Anomaly"] += 5.0
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "enso.csv")
            src.to_csv(p, index=False)
            with mock.patch.object(dp, "ENSO_PATH", p):
                new = quiet(dp.load_enso).set_index("YM")["ONI"]
        t = pd.Period("2015-05", "M")
        self.assertEqual(base[t], new[t])                      # t+1 changed, ONI(t) did not
        self.assertNotEqual(base[t + 1], new[t + 1])           # but ONI(t+1) did
        self.assertTrue(np.isclose(new[t + 1] - base[t + 1], 5.0 / 3))

    def test_e_lag_features(self):
        f = FRAME.set_index("YM")
        self.assertTrue((np.diff(f.index.astype("int64")) == 1).all())  # consecutive months
        pd.testing.assert_series_equal(
            f["ONI_lag2"].iloc[2:].reset_index(drop=True), f["ONI"].iloc[:-2].reset_index(drop=True),
            check_names=False)
        pd.testing.assert_series_equal(
            f["inflow_lag1_mcm"].iloc[1:].reset_index(drop=True),
            f["inflow_mcm"].iloc[:-1].reset_index(drop=True), check_names=False)


class TestSplitAndScaler(unittest.TestCase):
    def test_f_chronological_split(self):
        with contextlib.redirect_stdout(io.StringIO()):
            Xtr, Xva, Xte, ytr, yva, yte, df = tm.split_data(CLEAN.copy())
        self.assertEqual((len(Xtr), len(Xva), len(Xte)), (57, 24, 35))
        d = df["date"]
        self.assertLess(d[Xtr.index].max(), d[Xva.index].min())
        self.assertLess(d[Xva.index].max(), d[Xte.index].min())
        self.assertEqual(len(set(Xtr.index) | set(Xva.index) | set(Xte.index)), 116)

    def test_g_scaler_fit_on_pre_test_only(self):
        with contextlib.redirect_stdout(io.StringIO()):
            Xtr, Xva, Xte, *_ = tm.split_data(CLEAN.copy())
        pre = pd.concat([Xtr, Xva])
        sc = tm.fit_scaler(pre)
        self.assertEqual(sc.n_samples_seen_, 81)
        np.testing.assert_allclose(sc.mean_, pre.mean().values)
        with_test = tm.fit_scaler(pd.concat([pre, Xte]))
        self.assertFalse(np.allclose(sc.mean_, with_test.mean_))


class TestSavedArtifacts(unittest.TestCase):
    def test_h_metrics_match_predictions(self):
        m = pd.read_csv(os.path.join(MODELS, "metrics.csv")).set_index("model")
        p = pd.read_csv(os.path.join(MODELS, "predictions.csv"))
        t = p[p["split"] == "test"]
        rmse = math.sqrt(((t["svr_pred"] - t[config.TARGET_COL]) ** 2).mean())
        self.assertEqual(len(t), 35)
        self.assertAlmostEqual(m.loc["SVR-RBF", "RMSE"], rmse, delta=0.01)


class TestEvaluationHelpers(unittest.TestCase):
    def test_mbb_indices(self):
        import evaluation as ev
        idx = ev.mbb_indices(35, 3, 2000, 42)
        self.assertEqual(idx.shape, (2000, 35))
        self.assertTrue(idx.min() >= 0 and idx.max() <= 34)
        self.assertTrue((idx[:, 1] - idx[:, 0] == 1).all())    # contiguous blocks
        self.assertTrue((idx[:, 4] - idx[:, 3] == 1).all())
        np.testing.assert_array_equal(idx, ev.mbb_indices(35, 3, 2000, 42))  # deterministic

    def test_finite_sample_quantile(self):
        import evaluation as ev
        r = np.arange(24, 0, -1.0)           # 1..24, unsorted
        self.assertEqual(ev.conformal_half_width(r, 0.8), 20.0)   # ceil(25*.8)=20
        self.assertEqual(ev.conformal_half_width(r, 0.9), 23.0)   # ceil(25*.9)=23
        self.assertTrue(math.isinf(ev.conformal_half_width(np.arange(1.0, 6), 0.9)))  # k=6 > n=5

    def test_dm_h1_equals_one_sample_t(self):
        import evaluation as ev
        from scipy import stats
        rng = np.random.default_rng(0)
        e1, e2 = rng.normal(size=35) * 2, rng.normal(size=35)
        stat, p = ev.dm_test(e1, e2)
        ref = stats.ttest_1samp(e1 ** 2 - e2 ** 2, 0.0)
        self.assertAlmostEqual(stat, ref.statistic, places=9)
        self.assertAlmostEqual(p, ref.pvalue, places=9)


class TestEvaluationOutputs(unittest.TestCase):
    def read(self, name):
        path = os.path.join(MODELS, name)
        self.assertTrue(os.path.exists(path), name + " missing - run evaluation.py")
        return pd.read_csv(path)

    def test_i_metrics_ci_schema_and_ordering(self):
        df = self.read("metrics_ci.csv")
        need = ["model", "n"] + [f"{m}{s}" for m in ("RMSE", "MAE", "R2", "skill_vs_climatology")
                                 for s in ("", "_lo", "_hi")]
        for c in need:
            self.assertIn(c, df.columns)
        self.assertEqual(set(df["model"]), {"SVR-RBF", "LinearRegression", "Ridge", "RandomForest",
                                            "Persistence (naive)", "Climatology"})
        self.assertFalse(df[need[1:]].isna().any().any())
        for m in ("RMSE", "MAE", "R2", "skill_vs_climatology"):
            self.assertTrue((df[m + "_lo"] <= df[m] + 1e-9).all(), m)
            self.assertTrue((df[m] <= df[m + "_hi"] + 1e-9).all(), m)
        self.assertTrue((df["n"] == 35).all())
        t = self.read("paired_tests.csv")
        self.assertEqual(len(t), 4)
        for c in ("comparison", "mean_sq_err_diff", "ci_lo", "ci_hi", "dm_stat", "dm_p"):
            self.assertIn(c, t.columns)
        self.assertFalse(t[["mean_sq_err_diff", "ci_lo", "ci_hi", "dm_stat", "dm_p"]].isna().any().any())
        self.assertTrue(((t["dm_p"] >= 0) & (t["dm_p"] <= 1)).all())
        r = self.read("rolling_origin.csv")
        self.assertEqual(set(r["fold"].astype(str)), {"2016", "2017", "2018", "2019", "2020", "pooled"})
        self.assertFalse(r[["n", "RMSE", "MAE", "R2"]].isna().any().any())
        fi = self.read("feature_importance.csv")
        self.assertFalse(fi[["importance_mean", "importance_std"]].isna().any().any())
        iv = self.read("intervals.csv")
        self.assertEqual(len(iv), 35)
        with open(os.path.join(MODELS, "conformal.json"), encoding="utf-8") as fh:
            cj = json.load(fh)
        for k in ("level_80_half_width", "level_90_half_width", "n_calibration", "calibration",
                  "test_coverage_80", "test_coverage_90"):
            self.assertIn(k, cj)
        self.assertEqual(cj["n_calibration"], 24)
        self.assertLessEqual(cj["level_80_half_width"], cj["level_90_half_width"])

    def test_i2_metrics_ci_reproduces_metrics_csv(self):
        ci = self.read("metrics_ci.csv").set_index("model")
        ref = pd.read_csv(os.path.join(MODELS, "metrics.csv")).set_index("model")
        for m in ref.index:
            for c in ("RMSE", "MAE", "R2"):
                self.assertAlmostEqual(ci.loc[m, c], ref.loc[m, c], delta=0.01, msg=f"{m} {c}")

    def test_j_lead_time_h1_reproduces_metrics_and_ablation(self):
        lt = self.read("lead_time.csv")
        self.assertEqual(sorted(lt["horizon"].unique()), [1, 3, 6])
        h1 = lt[(lt["horizon"] == 1) & (lt["model"] != "ENSO_gain")].set_index("model")
        self.assertTrue((h1["n"] == 35).all())
        ref = pd.read_csv(os.path.join(MODELS, "metrics.csv")).set_index("model")
        abl = pd.read_csv(os.path.join(MODELS, "ablation.csv")).set_index("model")
        pairs = [("SVR full", ref, "SVR-RBF"), ("Linear full", ref, "LinearRegression"),
                 ("Persistence", ref, "Persistence (naive)"),
                 ("SVR no-ENSO", abl, "SVR-RBF  (no ENSO)"), ("Linear no-ENSO", abl, "Linear (no ENSO)")]
        for mine, tab, theirs in pairs:
            self.assertAlmostEqual(h1.loc[mine, "R2"], tab.loc[theirs, "R2"], delta=0.02, msg=mine)
            self.assertAlmostEqual(h1.loc[mine, "RMSE"], tab.loc[theirs, "RMSE"], delta=0.5, msg=mine)  # 80 vs 81 training rows (see EVALUATION_SUMMARY)
        g = lt[lt["model"] == "ENSO_gain"]
        self.assertEqual(sorted(g["horizon"]), [1, 3, 6])
        for c in ("enso_gain_svr", "enso_gain_svr_lo", "enso_gain_svr_hi",
                  "enso_gain_linear", "enso_gain_linear_lo", "enso_gain_linear_hi"):
            self.assertFalse(g[c].isna().any(), c)
        self.assertTrue((g["enso_gain_svr_lo"] <= g["enso_gain_svr_hi"]).all())


if __name__ == "__main__":
    unittest.main()
