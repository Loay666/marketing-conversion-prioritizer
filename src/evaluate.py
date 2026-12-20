"""Final evaluation, error analysis and the operating-point study.

Member 03's ``evaluation.py`` / ``error_analysis.py`` / ``explainability.py`` are
the authoritative implementations and are **reused**, not rewritten. They write
into their own folder by default, which would modify a protected workspace, so
this module redirects their output directories to ``outputs/`` and their model
path to the root artifact before calling them.

Nothing inside the Member folders is created, modified or deleted.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from src import cfg


def wire_member_modules():
    """Redirect Member 03's output paths to ``outputs/`` and return the modules."""
    cfg.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    cfg.FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    import error_analysis as ea  # noqa: PLC0415  (Member 03, read-only reuse)
    import evaluation as ev  # noqa: PLC0415
    import explainability as ex  # noqa: PLC0415

    ev.REPORTS_DIR = cfg.REPORTS_DIR
    ev.VIZ_DIR = cfg.FIGURES_DIR
    ev.BEST_MODEL_PATH = cfg.MODEL_PATH
    ex.ARTIFACT_PATH = cfg.REPORTS_DIR / "shap_artifacts.joblib"
    return ev, ea, ex


# ------------------------------------------------------------------ operating point
def metrics_at_threshold(y_true, y_score, threshold: float) -> dict:
    """Classification metrics for one explicit decision threshold."""
    from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                                 f1_score, precision_score, recall_score, roc_auc_score)

    predicted = (np.asarray(y_score) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, predicted)),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "pr_auc": float(average_precision_score(y_true, y_score)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "true_positive": int(tp), "false_positive": int(fp),
        "true_negative": int(tn), "false_negative": int(fn),
    }


def operating_point_report() -> dict:
    """Test metrics at the baseline threshold (0.50) and at the train-OOF threshold.

    The OOF threshold was chosen from training out-of-fold scores only (see
    ``src.train.select_threshold``); the test set is used here purely to *report*
    what that pre-registered operating point achieves.
    """
    predictions = pd.read_csv(cfg.REPORTS_DIR / "test_predictions.csv")
    y_true = predictions["y_true"].to_numpy()
    y_score = predictions["score"].to_numpy()
    operating = json.loads(cfg.OPERATING_POINT_PATH.read_text(encoding="utf-8"))

    report = {
        "baseline_threshold": metrics_at_threshold(y_true, y_score, cfg.DECISION_THRESHOLD),
        "oof_selected_threshold": metrics_at_threshold(
            y_true, y_score, operating["threshold"]),
        "oof_threshold_value": operating["threshold"],
        "threshold_source": operating["source"],
        "note": ("Both rows use the same untouched test split and the same model; only the "
                 "decision threshold differs. ROC-AUC and PR-AUC are threshold-independent."),
    }
    (cfg.REPORTS_DIR / "operating_point_test.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")

    # Threshold sweep table (descriptive, does not change the shipped threshold).
    grid = np.round(np.arange(0.10, 0.91, 0.05), 2)
    sweep = pd.DataFrame([metrics_at_threshold(y_true, y_score, t) for t in grid])
    sweep.to_csv(cfg.REPORTS_DIR / "threshold_sweep.csv", index=False)
    return report


# ------------------------------------------------------------------------- driver
def run_evaluation() -> dict:
    """Final test evaluation + error analysis. Writes only to ``outputs/``."""
    ev, ea, _ = wire_member_modules()
    metrics = ev.run_evaluation()
    operating = operating_point_report()
    ea.run_error_analysis()
    return {"test_metrics": metrics, "operating_point": operating}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Final evaluation and error analysis")
    parser.add_argument("--skip-error-analysis", action="store_true")
    args = parser.parse_args(argv)

    ev, ea, _ = wire_member_modules()
    metrics = ev.run_evaluation()
    operating = operating_point_report()
    if not args.skip_error_analysis:
        ea.run_error_analysis()
    print("\nOperating point comparison (same test split, same model):")
    table = pd.DataFrame({
        "baseline @0.50": operating["baseline_threshold"],
        "OOF-selected": operating["oof_selected_threshold"],
    }).loc[["threshold", "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]]
    print(table.round(4).to_string())
    print(f"\nTest metrics : {cfg.REPORTS_DIR.relative_to(cfg.ROOT)}/test_metrics.json")
    print(f"Figures      : {cfg.FIGURES_DIR.relative_to(cfg.ROOT)}/")
    return 0 if metrics.get("accuracy", 0) > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
