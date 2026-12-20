"""Member 03 - final test evaluation of the model selected by Member 02.

The test split is rebuilt with the EXACT same function/seed used in M2 and is
evaluated here once for reporting. Nothing in this module tunes or selects models.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, average_precision_score, brier_score_loss, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score, roc_curve,
    precision_recall_curve, classification_report,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
M2_DIR = ROOT / "Member_02_Model_Development"
for p in (str(M2_DIR), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import joblib  # noqa: E402
import m02_pipeline as m2  # noqa: E402

REPORTS_DIR = HERE / "reports"
VIZ_DIR = HERE / "visualizations"
BEST_MODEL_PATH = M2_DIR / "models" / "best_model.joblib"
THRESHOLD = 0.5


def load_context():
    """Load the exact M2 split, the saved best model and its input schema."""
    X, y = m2.load_data()
    X_train, X_test, y_train, y_test = m2.split_data(X, y)
    model = joblib.load(BEST_MODEL_PATH)
    info = json.loads((M2_DIR / "models" / "model_info.json").read_text(encoding="utf-8"))
    schema = json.loads((M2_DIR / "models" / "input_schema.json").read_text(encoding="utf-8"))
    return {"X": X, "y": y, "X_train": X_train, "X_test": X_test,
            "y_train": y_train, "y_test": y_test, "model": model,
            "info": info, "schema": schema}


def scores_for(model, X) -> np.ndarray:
    return model.predict_proba(X)[:, 1]


def metrics_at_threshold(y_true, y_score, threshold: float = THRESHOLD) -> dict:
    y_pred = (np.asarray(y_score) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "pr_auc": float(average_precision_score(y_true, y_score)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "true_positive": int(tp), "false_positive": int(fp),
        "true_negative": int(tn), "false_negative": int(fn),
        "positive_rate": float(np.mean(y_true)),
    }


def _savefig(name: str):
    VIZ_DIR.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(VIZ_DIR / name, dpi=130, bbox_inches="tight")
    plt.close()


def run_evaluation() -> dict:
    """Evaluate the selected model on the untouched test split exactly once."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    VIZ_DIR.mkdir(parents=True, exist_ok=True)
    ctx = load_context()
    model, X_test, y_test = ctx["model"], ctx["X_test"], ctx["y_test"]

    # --- the single final test evaluation (no selection, no tuning) -----------------
    score = scores_for(model, X_test)
    pred = (score >= THRESHOLD).astype(int)
    metrics = metrics_at_threshold(y_test, score, THRESHOLD)
    (REPORTS_DIR / "test_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8")

    pred_df = X_test.copy()
    pred_df["y_true"] = y_test.to_numpy()
    pred_df["y_pred"] = pred
    pred_df["score"] = score
    pred_df.to_csv(REPORTS_DIR / "test_predictions.csv", index=False)

    cm = confusion_matrix(y_test, pred, labels=[0, 1])
    pd.DataFrame(cm, index=["actual_no", "actual_yes"],
                 columns=["pred_no", "pred_yes"]).to_csv(REPORTS_DIR / "confusion_matrix.csv")
    report = classification_report(y_test, pred, target_names=["no", "yes"], digits=4)
    (REPORTS_DIR / "classification_report.txt").write_text(report, encoding="utf-8")

    fig, ax = plt.subplots(figsize=(5, 4))
    sns_cm = pd.DataFrame(cm, index=["Actual no", "Actual yes"],
                          columns=["Predicted no", "Predicted yes"])
    import seaborn as sns
    sns.heatmap(sns_cm, annot=True, fmt="d", cmap="Blues", ax=ax)
    ax.set_title("Confusion Matrix - final test set")
    _savefig("confusion_matrix.png")

    fpr, tpr, _ = roc_curve(y_test, score)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.plot(fpr, tpr, label=f"ROC (AUC={metrics['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="grey", label="Chance")
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC Curve - test set")
    ax.legend(loc="lower right")
    _savefig("roc_curve.png")

    prec, rec, _ = precision_recall_curve(y_test, score)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.plot(rec, prec, label=f"PR (AUC={metrics['pr_auc']:.3f})")
    ax.axhline(y_test.mean(), ls="--", color="grey", label=f"Baseline={y_test.mean():.3f}")
    ax.set(xlabel="Recall", ylabel="Precision", title="Precision-Recall Curve - test set")
    ax.legend(loc="lower left")
    _savefig("precision_recall_curve.png")

    # --- threshold analysis (descriptive only; threshold kept at M2's default 0.5) ---
    thresholds = np.round(np.arange(0.10, 0.91, 0.05), 2)
    rows = [metrics_at_threshold(y_test, score, t) for t in thresholds]
    pd.DataFrame(rows).to_csv(REPORTS_DIR / "threshold_analysis.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for k, color in [("precision", "tab:blue"), ("recall", "tab:orange"), ("f1", "tab:green")]:
        ax.plot(thresholds, [r[k] for r in rows], marker="o", label=k, color=color)
    ax.axvline(THRESHOLD, ls="--", color="red", label="used threshold 0.50")
    ax.set(xlabel="Threshold", ylabel="Score", title="Threshold Analysis - test set")
    ax.legend()
    _savefig("threshold_analysis.png")

    # --- reliability / calibration: TRAIN only, out-of-fold, no test information -------
    cv = StratifiedKFold(5, shuffle=True, random_state=m2.RANDOM_STATE)
    oof_score = cross_val_predict(model, ctx["X_train"], ctx["y_train"],
                                  cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
    np.save(REPORTS_DIR / "train_oof_scores.npy", oof_score)
    brier_oof = brier_score_loss(ctx["y_train"], oof_score)
    from sklearn.calibration import calibration_curve
    prob_true, prob_pred = calibration_curve(ctx["y_train"], oof_score, n_bins=10)
    pd.DataFrame({"mean_prediction_score": prob_pred,
                  "observed_positive_fraction": prob_true}).to_csv(
        REPORTS_DIR / "reliability_calibration.csv", index=False)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.plot(prob_pred, prob_true, marker="o", label="Out-of-fold (train)")
    ax.plot([0, 1], [0, 1], "--", color="grey", label="Perfect calibration")
    ax.set(xlabel="Mean prediction score", ylabel="Observed positive fraction",
           title="Reliability (train out-of-fold only)")
    ax.legend()
    _savefig("reliability_calibration.png")

    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.hist(score[y_test == 0], bins=30, alpha=0.7, label="Actual no")
    ax.hist(score[y_test == 1], bins=30, alpha=0.7, label="Actual yes")
    ax.axvline(THRESHOLD, color="red", ls="--", label="threshold 0.5")
    ax.set(xlabel="Prediction score", ylabel="Clients", title="Prediction Score Distribution - test")
    ax.legend()
    _savefig("score_distribution.png")

    bands = pd.cut(score, [-0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 1.01],
                   labels=["<0.10", "0.10-0.25", "0.25-0.50", "0.50-0.75", "0.75-0.90", ">0.90"])
    reliability = pd.DataFrame({"band": bands, "y": y_test.to_numpy(), "score": score})
    conf = reliability.groupby("band", observed=False).agg(
        clients=("y", "size"), observed_positive_rate=("y", "mean"),
        mean_score=("score", "mean")).round(4)
    conf.to_csv(REPORTS_DIR / "confidence_bands.csv")

    report_md = f"""# Final test evaluation (Member 03)

Selected model: **{ctx['info']['best_model']}** (selected by Member 02 using train/validation
cross-validation only). The test split is the exact `m2.split_data()` split (seed 42, 20%),
and was not used for tuning or model selection.

| Metric | Value |
|---|---|
| Accuracy | {metrics['accuracy']:.4f} |
| Precision (yes) | {metrics['precision']:.4f} |
| Recall (yes) | {metrics['recall']:.4f} |
| F1 (yes) | {metrics['f1']:.4f} |
| ROC-AUC | {metrics['roc_auc']:.4f} |
| PR-AUC | {metrics['pr_auc']:.4f} |
| Specificity | {metrics['specificity']:.4f} |
| Threshold | {metrics['threshold']:.2f} |

Confusion matrix: TP={metrics['true_positive']}, FP={metrics['false_positive']},
TN={metrics['true_negative']}, FN={metrics['false_negative']}. Test positive rate:
{metrics['positive_rate']:.4f}.

## Reliability note
The tuned model uses `class_weight='balanced'`; `predict_proba` values are shifted by the
class weights and are **not calibrated probabilities**. They are used as relative scores for
ranking clients. Train-only out-of-fold Brier score: **{brier_oof:.4f}**. The reliability plot
uses out-of-fold predictions on the TRAIN split only, so no test information is used for
calibration assessment. Treat the displayed values as prediction scores, not as the literal
chance of subscription.

## Artifacts
- `test_predictions.csv`, `confusion_matrix.csv`, `classification_report.txt`,
  `test_metrics.json`, `threshold_analysis.csv`, `confidence_bands.csv`,
  `reliability_calibration.csv`
- `../visualizations/`: confusion_matrix.png, roc_curve.png, precision_recall_curve.png,
  threshold_analysis.png, reliability_calibration.png, score_distribution.png
"""
    (REPORTS_DIR / "evaluation_report.md").write_text(report_md, encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print(f"Train out-of-fold Brier score: {brier_oof:.4f}")
    return metrics


if __name__ == "__main__":
    run_evaluation()
