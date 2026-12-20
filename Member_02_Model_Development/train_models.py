"""Member 02 - genuine baselines, CV comparison, imbalance study, tuning and saving.

Run:  python Member_02_Model_Development/train_models.py [--data path.csv] [--fast]

Only the TRAIN split is used here. The test split is never touched (Member 03 owns it).
Genuine default baselines use sklearn's default estimator parameters; class weighting
is evaluated separately and used only for the tuned/imbalance experiments.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import pandas as pd
from scipy.stats import loguniform
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_validate

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m02_pipeline as m2  # noqa: E402

SCORING = {"roc_auc": "roc_auc", "pr_auc": "average_precision",
           "f1": "f1", "recall": "recall", "precision": "precision"}

# scale=True only matters for the linear model; trees do not need scaling.
MODEL_SPECS = {
    "LogisticRegression": dict(scale=True),
    "RandomForest": dict(scale=False),
    "HistGradientBoosting": dict(scale=False),
}

PARAM_DISTS = {
    "LogisticRegression": {
        "model__C": loguniform(1e-3, 1e2),
    },
    "RandomForest": {
        "model__n_estimators": [200, 300, 400],
        "model__max_depth": [None, 8, 12, 20],
        "model__min_samples_leaf": [1, 2, 5, 10],
        "model__max_features": ["sqrt", "log2", 0.5],
    },
    "HistGradientBoosting": {
        "model__learning_rate": loguniform(0.02, 0.3),
        "model__max_iter": [100, 200, 300],
        "model__max_leaf_nodes": [15, 31, 63],
        "model__min_samples_leaf": [20, 50, 100],
        "model__l2_regularization": loguniform(1e-3, 10),
    },
}


def make_models(use_fe: bool = True, class_weight=None) -> dict:
    """Base pipelines. With class_weight=None these are genuine sklearn defaults
    (only random_state is fixed for reproducibility)."""
    est = {
        "LogisticRegression": LogisticRegression(max_iter=2000, class_weight=class_weight),
        "RandomForest": RandomForestClassifier(class_weight=class_weight,
                                               random_state=m2.RANDOM_STATE),
        "HistGradientBoosting": HistGradientBoostingClassifier(class_weight=class_weight,
                                                               random_state=m2.RANDOM_STATE),
    }
    return {n: m2.build_pipeline(e, use_fe=use_fe, **MODEL_SPECS[n]) for n, e in est.items()}


def make_balanced_models(use_fe: bool = True) -> dict:
    """Separate imbalance experiment: class_weight='balanced' for every estimator."""
    return make_models(use_fe=use_fe, class_weight="balanced")


def cv_table(pipes: dict, X, y, cv) -> pd.DataFrame:
    """Cross-validated scores + runtime for each pipeline (same folds for everyone)."""
    rows = []
    for name, pipe in pipes.items():
        t0 = time.perf_counter()
        r = cross_validate(pipe, X, y, cv=cv, scoring=SCORING, n_jobs=-1)
        row = {"model": name}
        for k in SCORING:
            row[k] = r[f"test_{k}"].mean()
        row["roc_auc_std"] = r["test_roc_auc"].std()
        row["fit_time_per_fold_s"] = r["fit_time"].mean()
        row["total_runtime_s"] = time.perf_counter() - t0
        rows.append(row)
    return pd.DataFrame(rows).set_index("model")


def run_baseline(X, y, cv):
    """Genuine default parameters, identical pipeline for all three algorithms."""
    return cv_table(make_models(), X, y, cv)


def run_fe_comparison(X, y, cv, baseline_with_fe: pd.DataFrame) -> pd.DataFrame:
    """Same default models, with vs without feature engineering (leakage cols dropped in both)."""
    without = cv_table(make_models(use_fe=False), X, y, cv)
    out = pd.concat({"without_FE": without[["roc_auc", "pr_auc", "f1", "recall"]],
                     "with_FE": baseline_with_fe[["roc_auc", "pr_auc", "f1", "recall"]]}, axis=1)
    for m in ["roc_auc", "pr_auc", "f1", "recall"]:
        out[("delta", m)] = out[("with_FE", m)] - out[("without_FE", m)]
    return out


def run_imbalance_comparison(X, y, cv, baseline_default: pd.DataFrame) -> pd.DataFrame:
    """class_weight=None (genuine default) vs class_weight='balanced' (separate experiment)."""
    balanced = cv_table(make_balanced_models(), X, y, cv)
    out = pd.concat({"no_weighting": baseline_default[["roc_auc", "pr_auc", "f1", "recall"]],
                     "balanced": balanced[["roc_auc", "pr_auc", "f1", "recall"]]}, axis=1)
    return out


def run_tuning(X, y, cv, n_iter: int):
    """RandomizedSearchCV on the balanced variants (the imbalance study showed why).

    Optimises ROC-AUC, the ranking metric for contact prioritisation. Test data is never used.
    """
    searches, results = {}, []
    for name, pipe in make_balanced_models().items():
        t0 = time.perf_counter()
        n = min(n_iter, 25) if name == "LogisticRegression" else n_iter
        s = RandomizedSearchCV(pipe, PARAM_DISTS[name], n_iter=n, scoring="roc_auc", cv=cv,
                               random_state=m2.RANDOM_STATE, n_jobs=-1, refit=True)
        s.fit(X, y)
        searches[name] = s
        df = pd.DataFrame(s.cv_results_)
        df.insert(0, "model", name)
        results.append(df.sort_values("rank_test_score")[
            ["model", "rank_test_score", "mean_test_score", "std_test_score",
             "mean_fit_time", "params"]])
        print(f"  tuned {name}: best CV ROC-AUC={s.best_score_:.4f} "
              f"({time.perf_counter() - t0:.0f}s)")
    return searches, pd.concat(results, ignore_index=True)


def feature_log_markdown() -> str:
    return """# Feature log (Member 02)

| Action | Feature | Reason |
|---|---|---|
| Removed | `duration` | Known only after the call -> leakage; not usable for pre-contact ranking |
| Removed | `campaign` | Excluded by Member 01 (not known before contact); keeps the model consistent with M1's Streamlit form |
| Added | `was_contacted_before` | `pdays > 0` (M1's cleaned file uses 0 for never contacted; raw uses -1) |
| Removed | `previously_contacted` | M1's column, identical to `was_contacted_before`; re-derived in the pipeline |
| Added | `previous_success` | Previous campaign outcome == success |
| Added | `has_any_loan` | housing loan OR personal loan |
| Added | `has_negative_balance` | Flag for overdrawn clients |
| Added | `age_group` | <30, 30-44, 45-59, 60+ |
| Kept | `month` | Kept as a category: converting it to a number hurt scores (seasonal effect is non-linear) |
| Modified | `pdays` | never contacted (<= 0) -> NaN, then median imputation |
| Modified | `balance` | Signed log transform (heavy right tail and negatives) |
| Modified | `previous` | Capped at 10 (outliers) |
| Kept as level | `unknown` | A recorded category on job/education/contact/poutcome, not a missing value |

Baselines use genuine sklearn defaults (`class_weight=None`). `class_weight='balanced'` is a
separate imbalance experiment and is the configuration tuned for the final candidate, because
the positive class is only ~11.7% of clients. No resampling is used (no leakage risk).
"""


def save_artifacts(X_train, searches, tuned_table, best_name, selection_evidence=None):
    m2.MODELS_DIR.mkdir(exist_ok=True)
    for name, s in searches.items():
        joblib.dump(s.best_estimator_, m2.MODELS_DIR / f"{name}_tuned.joblib", compress=("xz", 3))
    joblib.dump(searches[best_name].best_estimator_, m2.MODELS_DIR / "best_model.joblib")
    with open(m2.MODELS_DIR / "input_schema.json", "w", encoding="utf-8") as f:
        json.dump(m2.build_schema(X_train), f, indent=2, ensure_ascii=False)
    info = {"best_model": best_name,
            "best_params": {k: (v.item() if hasattr(v, "item") else v)
                            for k, v in searches[best_name].best_params_.items()},
            "random_state": m2.RANDOM_STATE, "test_size": m2.TEST_SIZE,
            "selection_evidence": selection_evidence,
            "probability_note": "Tuned models use class_weight='balanced': scores are for "
                                "RANKING, not calibrated probabilities."}
    with open(m2.MODELS_DIR / "model_info.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, default=str)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--n-iter", type=int, default=10, help="RandomizedSearchCV iterations")
    ap.add_argument("--cv", type=int, default=5)
    ap.add_argument("--fast", action="store_true", help="3 folds, 4 iterations (smoke test)")
    a = ap.parse_args(argv)
    if a.fast:
        a.cv, a.n_iter = 3, 4

    m2.REPORTS_DIR.mkdir(exist_ok=True)
    X, y = m2.load_data(a.data)
    X_train, X_test, y_train, y_test = m2.split_data(X, y)  # X_test is NOT used below
    del X_test, y_test
    print(f"Data: {m2.find_data() if a.data is None else a.data}")
    print(f"Train rows: {len(X_train)} | positive rate: {y_train.mean():.3f}")

    cv = StratifiedKFold(a.cv, shuffle=True, random_state=m2.RANDOM_STATE)

    print("1) Genuine default baselines (sklearn defaults, same pipeline)")
    base = run_baseline(X_train, y_train, cv)
    base.to_csv(m2.REPORTS_DIR / "model_comparison_baseline.csv")
    print(base.round(4))

    print("2) Feature engineering: before vs after")
    run_fe_comparison(X_train, y_train, cv, base).to_csv(
        m2.REPORTS_DIR / "feature_engineering_comparison.csv")

    print("3) Class imbalance: no weighting vs balanced (separate from baseline)")
    run_imbalance_comparison(X_train, y_train, cv, base).to_csv(
        m2.REPORTS_DIR / "imbalance_comparison.csv")

    print("4) Hyperparameter tuning (train split only)")
    searches, tuning = run_tuning(X_train, y_train, cv, a.n_iter)
    tuning.to_csv(m2.REPORTS_DIR / "hyperparameter_tuning_results.csv", index=False)

    print("5) Default vs tuned (re-scored on DIFFERENT folds to reduce selection bias)")
    cv2 = StratifiedKFold(a.cv, shuffle=True, random_state=7)
    tuned = cv_table({n: s.best_estimator_ for n, s in searches.items()}, X_train, y_train, cv2)
    default = cv_table(make_models(), X_train, y_train, cv2)
    final = pd.concat({"default": default, "tuned": tuned}, axis=1)
    final.to_csv(m2.REPORTS_DIR / "model_comparison_final.csv")
    print(final[[("default", "roc_auc"), ("tuned", "roc_auc")]].round(4))

    best = tuned.sort_values(["roc_auc", "pr_auc"], ascending=False).index[0]
    print(f"Best model (train/validation evidence only): {best}")

    evidence = {
        "selection_folds": f"StratifiedKFold({a.cv}, shuffle=True, random_state=7) on TRAIN only",
        "tuned_cv_roc_auc": {n: float(v) for n, v in tuned["roc_auc"].items()},
        "tuned_cv_pr_auc": {n: float(v) for n, v in tuned["pr_auc"].items()},
        "genuine_default_cv_roc_auc": {n: float(v) for n, v in default["roc_auc"].items()},
    }
    save_artifacts(X_train, searches, tuned, best, evidence)
    (m2.REPORTS_DIR / "feature_log.md").write_text(feature_log_markdown(), encoding="utf-8")
    print("Saved models/ and reports/. Done.")


if __name__ == "__main__":
    main()
