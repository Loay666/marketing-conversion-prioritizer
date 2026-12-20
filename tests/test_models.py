"""Model artifacts, reproducibility of the verified baseline, and training helpers."""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)

from src import cfg
from src import predict as predict_api
from src import train as train_module


# ------------------------------------------------------------------ shipped artifacts
def test_root_artifacts_exist():
    for path in (cfg.MODEL_PATH, cfg.SCHEMA_PATH, cfg.MODEL_INFO_PATH,
                 cfg.OPERATING_POINT_PATH):
        assert path.is_file(), path


def test_saved_model_is_a_complete_pipeline(model):
    assert list(model.named_steps) == ["fe", "pre", "model"]
    assert hasattr(model.named_steps["model"], "predict_proba")
    assert model.named_steps["model"].__class__.__name__ == "HistGradientBoostingClassifier"


def test_model_info_is_complete():
    info = json.loads(cfg.MODEL_INFO_PATH.read_text(encoding="utf-8"))
    assert info["best_model"] == "HistGradientBoosting"
    assert info["random_state"] == 42
    assert info["test_size"] == 0.2
    assert info["train_rows"] == 36168
    assert set(info["selection_evidence"]["tuned_cv_roc_auc"]) == set(cfg.MODEL_NAMES)
    assert "not calibrated" in info["probability_note"].lower()


def test_schema_contract(schema):
    assert schema["target"] == "y"
    assert schema["positive_class"] == "yes"
    assert len(schema["features"]) == 14
    assert set(schema["ignored_if_present"]) == {"duration", "campaign", "previously_contacted"}
    assert "duration" not in schema["features"]
    assert "campaign" not in schema["features"]
    for name, spec in schema["features"].items():
        if spec["type"] == "numeric":
            assert {"min", "max", "median"} <= set(spec)
            assert spec["min"] <= spec["median"] <= spec["max"]
        else:
            assert spec["type"] == "categorical"
            assert len(spec["allowed"]) >= 2


def test_three_algorithms_were_compared():
    table = pd.read_csv(cfg.REPORTS_DIR / "model_comparison_final.csv", header=[0, 1],
                        index_col=0)
    assert set(table.index) == set(cfg.MODEL_NAMES)
    for metric in ["roc_auc", "pr_auc", "f1", "recall", "precision", "accuracy"]:
        assert ("default", metric) in table.columns
        assert ("tuned", metric) in table.columns
    assert "fit_time_per_fold_s" in table[("tuned", "fit_time_per_fold_s")].name


def test_tuning_beats_or_matches_default_on_roc_auc():
    table = pd.read_csv(cfg.REPORTS_DIR / "model_comparison_final.csv", header=[0, 1],
                        index_col=0)
    for name in cfg.MODEL_NAMES:
        assert table.loc[name, ("tuned", "roc_auc")] >= table.loc[name, ("default", "roc_auc")] - 1e-6


# ----------------------------------------------------------- baseline reproducibility
def test_saved_model_reproduces_committed_test_metrics(split, model):
    """The root artifact must give exactly the metrics Member 03 committed."""
    _, X_test, _, y_test = split
    scores = model.predict_proba(X_test)[:, 1]
    predicted = (scores >= cfg.DECISION_THRESHOLD).astype(int)

    committed = json.loads(
        (cfg.M3_REPORTS / "test_metrics.json").read_text(encoding="utf-8"))

    assert accuracy_score(y_test, predicted) == pytest.approx(committed["accuracy"], abs=1e-12)
    assert precision_score(y_test, predicted) == pytest.approx(committed["precision"], abs=1e-12)
    assert recall_score(y_test, predicted) == pytest.approx(committed["recall"], abs=1e-12)
    assert f1_score(y_test, predicted) == pytest.approx(committed["f1"], abs=1e-12)
    assert roc_auc_score(y_test, scores) == pytest.approx(committed["roc_auc"], abs=1e-12)
    assert average_precision_score(y_test, scores) == pytest.approx(
        committed["pr_auc"], abs=1e-12)
    tn, fp, fn, tp = confusion_matrix(y_test, predicted, labels=[0, 1]).ravel()
    assert (int(tn), int(fp), int(fn), int(tp)) == (
        committed["true_negative"], committed["false_positive"],
        committed["false_negative"], committed["true_positive"])


def test_root_reports_match_committed_baseline():
    root_metrics = json.loads((cfg.REPORTS_DIR / "test_metrics.json").read_text(encoding="utf-8"))
    committed = json.loads((cfg.M3_REPORTS / "test_metrics.json").read_text(encoding="utf-8"))
    assert set(root_metrics) == set(committed)
    for key, value in committed.items():
        if isinstance(value, float):
            assert root_metrics[key] == pytest.approx(value, abs=1e-12), key
        else:
            assert root_metrics[key] == value, key


def test_accuracy_floor_is_respected():
    metrics = json.loads((cfg.REPORTS_DIR / "test_metrics.json").read_text(encoding="utf-8"))
    assert metrics["accuracy"] >= 0.8251, "accuracy regressed below the verified baseline"
    assert metrics["roc_auc"] >= 0.8013
    assert metrics["recall"] >= 0.62


# ------------------------------------------------------------- operating point study
def test_operating_point_is_train_only_and_sane():
    operating = json.loads(cfg.OPERATING_POINT_PATH.read_text(encoding="utf-8"))
    assert 0.05 <= operating["threshold"] <= 0.95
    assert operating["baseline_threshold"] == 0.5
    assert "out-of-fold" in operating["source"]
    assert operating["oof_f1"] > operating["at_baseline_threshold"]["f1"]
    assert operating["oof_roc_auc"] > 0.78


def test_operating_point_test_report_uses_same_model():
    report = json.loads((cfg.REPORTS_DIR / "operating_point_test.json").read_text(encoding="utf-8"))
    baseline = report["baseline_threshold"]
    selected = report["oof_selected_threshold"]
    # ROC-AUC is threshold-independent: identical for both operating points
    assert baseline["roc_auc"] == pytest.approx(selected["roc_auc"], abs=1e-12)
    assert baseline["pr_auc"] == pytest.approx(selected["pr_auc"], abs=1e-12)
    assert selected["threshold"] == report["oof_threshold_value"]
    assert selected["accuracy"] >= baseline["accuracy"]


# ------------------------------------------------------------------ training helpers
def test_three_default_pipelines_are_balanced_by_construction():
    pipelines = train_module.default_pipelines()
    assert set(pipelines) == set(cfg.MODEL_NAMES)
    for name, pipeline in pipelines.items():
        estimator = pipeline.named_steps["model"]
        assert estimator.get_params()["class_weight"] is None  # genuine sklearn default
        assert estimator.__class__.__name__.startswith(name)
        assert hasattr(estimator, "predict_proba")


def test_recorded_tuned_pipelines_load():
    tuned, source = train_module.recorded_tuned_pipelines()
    assert set(tuned) == set(cfg.MODEL_NAMES)
    assert "tuned.joblib" in source
    for pipeline in tuned.values():
        assert pipeline.named_steps["model"].get_params()["class_weight"] == "balanced"


def test_select_best_prefers_highest_roc_auc():
    table = pd.DataFrame({"roc_auc": [0.77, 0.79, 0.80], "pr_auc": [0.4, 0.44, 0.43]},
                         index=["A", "B", "C"])
    assert train_module.select_best(table) == "C"


def test_select_threshold_maximises_f1_on_given_scores():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, size=2000)
    scores = np.clip(0.5 * y + rng.normal(0.25, 0.2, size=2000), 0, 1)
    result = train_module.select_threshold(y, scores)
    assert 0.05 <= result["threshold"] <= 0.95
    assert result["oof_f1"] >= f1_score(y, (scores >= 0.5).astype(int))


def test_cv_table_runs_on_a_small_subset(split):
    from sklearn.model_selection import StratifiedKFold

    X_train, _, y_train, _ = split
    small = X_train.head(1500)
    y_small = y_train.head(1500)
    pipelines = {name: pipe for name, pipe in train_module.default_pipelines().items()
                 if name != "RandomForest"}
    cv = StratifiedKFold(2, shuffle=True, random_state=42)
    table = train_module.cv_table(pipelines, small, y_small, cv)
    assert set(table.index) == {"LogisticRegression", "HistGradientBoosting"}
    for column in ["roc_auc", "pr_auc", "f1", "recall", "precision", "accuracy",
                   "fit_time_per_fold_s", "total_runtime_s"]:
        assert column in table.columns
    assert (table["total_runtime_s"] > 0).all()


def test_feature_engineering_effect_is_measured(split):
    from src import feature_engineering as fe

    X_train, _, y_train, _ = split
    table = fe.compare_feature_sets(X_train.head(1200), y_train.head(1200), folds=2, n_jobs=1)
    assert ("with_FE", "roc_auc") in table.columns
    assert ("without_FE", "roc_auc") in table.columns
    assert ("delta", "roc_auc") in table.columns
    assert len(table) == 3


def test_xai_artifacts_exist():
    assert (cfg.REPORTS_DIR / "global_feature_importance.csv").is_file()
    assert (cfg.REPORTS_DIR / "shap_artifacts.joblib").is_file()
    importance = pd.read_csv(cfg.REPORTS_DIR / "global_feature_importance.csv")
    assert len(importance) > 10
    assert importance["mean_abs_shap"].is_monotonic_decreasing
    artifact = joblib.load(cfg.REPORTS_DIR / "shap_artifacts.joblib")
    assert {"background", "feature_names", "explainer_kind", "base_value"} <= set(artifact)
