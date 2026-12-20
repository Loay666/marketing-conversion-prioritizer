"""Training pipeline: baselines, tuned candidates, selection, packaging.

Run from the repository root::

    python -m src.train                 # reproduce the shipped model (~2 min)
    python -m src.train --tune          # also re-run RandomizedSearchCV
    python -m src.train --fast          # smoke test (2 folds)

Design rules
------------
* Only the TRAIN split is ever seen here. The test split is not loaded.
* All preprocessing lives inside the sklearn Pipeline, so CV cannot leak.
* The three tuned candidates reuse the hyper-parameters Member 02 validated with
  RandomizedSearchCV (read from their fitted pipelines). ``--tune`` re-runs the
  search from scratch when a fully independent reproduction is required.
* Selection uses cross-validated ROC-AUC (the ranking metric that matters for
  contact prioritisation), then PR-AUC as a tie-breaker.
* The decision threshold is chosen from TRAIN out-of-fold scores only.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold,
                                     cross_val_predict, cross_validate)
from sklearn.pipeline import Pipeline

from src import cfg, data_loader
from src.preprocessing import build_pipeline

import m02_pipeline as m2  # noqa: E402

SCORING = {"roc_auc": "roc_auc", "pr_auc": "average_precision", "f1": "f1",
           "recall": "recall", "precision": "precision", "accuracy": "accuracy"}

# Search spaces (identical to the ones Member 02 used, kept for ``--tune``).
PARAM_DISTS = {
    "LogisticRegression": {"model__C": ("loguniform", 1e-3, 1e2)},
    "RandomForest": {
        "model__n_estimators": [200, 300, 400],
        "model__max_depth": [None, 8, 12, 20],
        "model__min_samples_leaf": [1, 2, 5, 10],
        "model__max_features": ["sqrt", "log2", 0.5],
    },
    "HistGradientBoosting": {
        "model__learning_rate": ("loguniform", 0.02, 0.3),
        "model__max_iter": [100, 200, 300],
        "model__max_leaf_nodes": [15, 31, 63],
        "model__min_samples_leaf": [20, 50, 100],
        "model__l2_regularization": ("loguniform", 1e-3, 10),
    },
}


# ------------------------------------------------------------------- model factories
def default_estimators(class_weight=None) -> dict:
    """Genuine sklearn defaults (only ``random_state`` is fixed)."""
    return {
        "LogisticRegression": LogisticRegression(max_iter=2000, class_weight=class_weight),
        "RandomForest": RandomForestClassifier(class_weight=class_weight,
                                               random_state=cfg.RANDOM_STATE),
        "HistGradientBoosting": HistGradientBoostingClassifier(class_weight=class_weight,
                                                               random_state=cfg.RANDOM_STATE),
    }


def default_pipelines() -> dict[str, Pipeline]:
    return {name: build_pipeline(est, scale=cfg.SCALE_BY_MODEL[name], use_fe=True)
            for name, est in default_estimators(class_weight=None).items()}


def balanced_pipelines() -> dict[str, Pipeline]:
    return {name: build_pipeline(est, scale=cfg.SCALE_BY_MODEL[name], use_fe=True)
            for name, est in default_estimators(class_weight="balanced").items()}


def recorded_tuned_pipelines() -> tuple[dict[str, Pipeline], str]:
    """Rebuild Member 02's tuned candidates from the saved fitted pipelines.

    Returns ``(pipelines, source)``. Falls back to the balanced defaults when the
    Member 02 artifacts are unavailable, and says so in ``source``.
    """
    tuned, missing = {}, []
    for name in cfg.MODEL_NAMES:
        path = cfg.M2_TUNED[name]
        if path.is_file():
            tuned[name] = clone(joblib.load(path))  # unfitted clone, same params
        else:
            missing.append(name)
    if not missing:
        return tuned, "Member_02_Model_Development/models/*_tuned.joblib (validated params)"
    fallback = balanced_pipelines()
    for name in missing:
        tuned[name] = fallback[name]
    return tuned, f"fallback to balanced defaults for: {', '.join(missing)}"


# ------------------------------------------------------------------------ evaluation
def cv_table(pipelines: dict[str, Pipeline], X, y, cv) -> pd.DataFrame:
    """Cross-validated scores and runtime for every candidate on identical folds."""
    rows = []
    for name, pipeline in pipelines.items():
        start = time.perf_counter()
        result = cross_validate(pipeline, X, y, cv=cv, scoring=SCORING, n_jobs=-1)
        row = {"model": name}
        row.update({k: float(result[f"test_{k}"].mean()) for k in SCORING})
        row["roc_auc_std"] = float(result["test_roc_auc"].std())
        row["fit_time_per_fold_s"] = float(result["fit_time"].mean())
        row["total_runtime_s"] = float(time.perf_counter() - start)
        rows.append(row)
        print(f"  {name:<22} ROC-AUC={row['roc_auc']:.4f}  PR-AUC={row['pr_auc']:.4f}  "
              f"F1={row['f1']:.4f}  ({row['total_runtime_s']:.1f}s)")
    return pd.DataFrame(rows).set_index("model")


def _distributions():
    from scipy.stats import loguniform

    def build(spec):
        out = {}
        for key, value in spec.items():
            if isinstance(value, tuple) and value[0] == "loguniform":
                out[key] = loguniform(value[1], value[2])
            else:
                out[key] = value
        return out

    return {name: build(spec) for name, spec in PARAM_DISTS.items()}


def tune_models(X, y, cv, n_iter: int) -> tuple[dict[str, Pipeline], pd.DataFrame]:
    """RandomizedSearchCV on the balanced pipelines (train split only)."""
    spaces = _distributions()
    tuned, rows = {}, []
    for name, pipeline in balanced_pipelines().items():
        start = time.perf_counter()
        search = RandomizedSearchCV(pipeline, spaces[name], n_iter=n_iter, scoring="roc_auc",
                                    cv=cv, random_state=cfg.RANDOM_STATE, n_jobs=-1, refit=True)
        search.fit(X, y)
        tuned[name] = clone(search.best_estimator_)
        table = pd.DataFrame(search.cv_results_)
        table.insert(0, "model", name)
        rows.append(table.sort_values("rank_test_score")[
            ["model", "rank_test_score", "mean_test_score", "std_test_score",
             "mean_fit_time", "params"]])
        print(f"  tuned {name}: best CV ROC-AUC={search.best_score_:.4f} "
              f"({time.perf_counter() - start:.0f}s)")
    return tuned, pd.concat(rows, ignore_index=True)


def select_best(table: pd.DataFrame) -> str:
    """Pick the candidate with the best CV ROC-AUC (PR-AUC breaks ties)."""
    return (table.sort_values(["roc_auc", "pr_auc"], ascending=False).index[0])


def oof_scores(pipeline: Pipeline, X, y, cv) -> np.ndarray:
    return cross_val_predict(pipeline, X, y, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]


def select_threshold(y_true, scores, grid=None) -> dict:
    """Choose the decision threshold that maximises F1 on OUT-OF-FOLD train scores.

    Returns the threshold together with the metrics it implies, so the trade-off
    can be documented rather than hidden.
    """
    grid = grid if grid is not None else np.round(np.arange(0.05, 0.951, 0.01), 2)
    best = {"threshold": cfg.DECISION_THRESHOLD, "f1": -1.0}
    for threshold in grid:
        predicted = (scores >= threshold).astype(int)
        score = f1_score(y_true, predicted, zero_division=0)
        if score > best["f1"]:
            best = {"threshold": float(threshold), "f1": float(score)}
    threshold = best["threshold"]
    predicted = (scores >= threshold).astype(int)
    return {
        "threshold": threshold,
        "source": "train out-of-fold F1-maximising grid search (step 0.01)",
        "oof_accuracy": float(accuracy_score(y_true, predicted)),
        "oof_precision": float(precision_score(y_true, predicted, zero_division=0)),
        "oof_recall": float(recall_score(y_true, predicted, zero_division=0)),
        "oof_f1": float(f1_score(y_true, predicted, zero_division=0)),
        "oof_roc_auc": float(roc_auc_score(y_true, scores)),
        "oof_pr_auc": float(average_precision_score(y_true, scores)),
        "baseline_threshold": cfg.DECISION_THRESHOLD,
    }


def _at(scores, y_true, threshold: float) -> dict:
    predicted = (scores >= threshold).astype(int)
    return {"threshold": threshold,
            "accuracy": float(accuracy_score(y_true, predicted)),
            "precision": float(precision_score(y_true, predicted, zero_division=0)),
            "recall": float(recall_score(y_true, predicted, zero_division=0)),
            "f1": float(f1_score(y_true, predicted, zero_division=0))}


# ---------------------------------------------------------------------------- driver
def train(cv_folds: int = cfg.CV_FOLDS, n_iter: int | None = None,
          data_path: str | None = None, verbose: bool = True) -> dict:
    """Run the full training pipeline and write the root ``models/`` artifacts."""
    cfg.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    cfg.REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    if data_path:
        frame = data_loader._read(Path(data_path))
        y = frame[cfg.TARGET].map({"yes": 1, "no": 0}).astype(int)
        X = frame.drop(columns=[cfg.TARGET])
    else:
        X, y = data_loader.load_xy()
    X_train, X_test, y_train, y_test = m2.split_data(X, y)
    del X_test, y_test  # the test split is never touched here
    if verbose:
        print(f"Dataset : {data_loader.dataset_path().relative_to(cfg.ROOT)}")
        print(f"Train   : {X_train.shape[0]:,} rows | positive rate {y_train.mean():.4f}")

    cv = StratifiedKFold(cv_folds, shuffle=True, random_state=cfg.RANDOM_STATE)

    if verbose:
        print("\n1) Genuine sklearn-default baselines (train CV)")
    baseline = cv_table(default_pipelines(), X_train, y_train, cv)
    baseline.to_csv(cfg.REPORTS_DIR / "model_comparison_baseline.csv")

    if n_iter:
        if verbose:
            print(f"\n2) RandomizedSearchCV ({n_iter} iterations, {cv_folds} folds, ROC-AUC)")
        tuned, tuning_table = tune_models(X_train, y_train, cv, n_iter)
        tuning_table.to_csv(cfg.REPORTS_DIR / "hyperparameter_tuning_results.csv", index=False)
        params_source = f"RandomizedSearchCV run in this session (n_iter={n_iter})"
    else:
        tuned, params_source = recorded_tuned_pipelines()
        if verbose:
            print(f"\n2) Tuned candidates (params from {params_source})")

    if verbose:
        print("   Re-scoring tuned candidates on the same folds:")
    tuned_table = cv_table(tuned, X_train, y_train, cv)
    comparison = pd.concat({"default": baseline, "tuned": tuned_table}, axis=1)
    comparison.to_csv(cfg.REPORTS_DIR / "model_comparison_final.csv")

    best_name = select_best(tuned_table)
    if verbose:
        print(f"\n3) Selected on train CV evidence: {best_name}")

    best_pipeline = tuned[best_name]
    scores = oof_scores(best_pipeline, X_train, y_train, cv)
    np.save(cfg.REPORTS_DIR / "train_oof_scores.npy", scores)
    operating_point = select_threshold(y_train, scores)
    operating_point["at_baseline_threshold"] = _at(scores, y_train, cfg.DECISION_THRESHOLD)
    operating_point["at_selected_threshold"] = _at(
        scores, y_train, operating_point["threshold"])

    # Fit the final estimator on the full training split and persist it.
    best_pipeline.fit(X_train, y_train)
    joblib.dump(best_pipeline, cfg.MODEL_PATH, compress=("xz", 3))
    cfg.SCHEMA_PATH.write_text(json.dumps(m2.build_schema(X_train), indent=2,
                                          ensure_ascii=False), encoding="utf-8")
    cfg.OPERATING_POINT_PATH.write_text(json.dumps(operating_point, indent=2), encoding="utf-8")

    info = {
        "best_model": best_name,
        "pipeline_steps": list(best_pipeline.named_steps),
        "best_params": {k: (v.item() if hasattr(v, "item") else v)
                        for k, v in best_pipeline.named_steps["model"].get_params().items()},
        "params_source": params_source,
        "random_state": cfg.RANDOM_STATE,
        "test_size": cfg.TEST_SIZE,
        "train_rows": int(len(X_train)),
        "positive_rate_train": float(y_train.mean()),
        "cv_folds": cv_folds,
        "selection_metric": "ROC-AUC (PR-AUC tie-break), train CV only",
        "selection_evidence": {
            "tuned_cv_roc_auc": {k: float(v) for k, v in tuned_table["roc_auc"].items()},
            "tuned_cv_pr_auc": {k: float(v) for k, v in tuned_table["pr_auc"].items()},
            "default_cv_roc_auc": {k: float(v) for k, v in baseline["roc_auc"].items()},
            "tuned_cv_accuracy": {k: float(v) for k, v in tuned_table["accuracy"].items()},
        },
        "default_threshold": cfg.DECISION_THRESHOLD,
        "oof_selected_threshold": operating_point["threshold"],
        "probability_note": ("Tuned models use class_weight='balanced': predict_proba scores "
                             "are RANKING scores, not calibrated probabilities."),
        "feature_note": ("Feature engineering, imputation, encoding and scaling are all "
                         "inside the saved Pipeline, which accepts raw client rows."),
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    cfg.MODEL_INFO_PATH.write_text(json.dumps(info, indent=2, default=str), encoding="utf-8")

    if verbose:
        print(f"   Saved {cfg.MODEL_PATH.relative_to(cfg.ROOT)} "
              f"({cfg.MODEL_PATH.stat().st_size / 1024:.0f} KB)")
        print(f"   Train-OOF F1-optimal threshold: {operating_point['threshold']:.2f} "
              f"(F1 {operating_point['oof_f1']:.4f})")
    return {"baseline": baseline, "tuned": tuned_table, "best_model": best_name,
            "operating_point": operating_point, "info": info}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cv", type=int, default=cfg.CV_FOLDS, help="CV folds")
    parser.add_argument("--n-iter", type=int, default=None,
                        help="run RandomizedSearchCV with this many iterations")
    parser.add_argument("--tune", action="store_true",
                        help="shorthand for --n-iter 10 (full re-tune)")
    parser.add_argument("--fast", action="store_true", help="2 folds, 2 iterations (smoke test)")
    parser.add_argument("--data", default=None, help="alternative CSV/XLSX dataset path")
    args = parser.parse_args(argv)
    n_iter = args.n_iter
    if args.tune:
        n_iter = n_iter or cfg.N_ITER_SEARCH
    if args.fast:
        args.cv, n_iter = 2, 2
    train(cv_folds=args.cv, n_iter=n_iter, data_path=args.data)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
