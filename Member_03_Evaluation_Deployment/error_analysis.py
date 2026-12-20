"""Member 03 - error analysis on the saved final test predictions (no re-selection)."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
for p in (str(HERE), str(HERE.parent / "Member_02_Model_Development")):
    if p not in sys.path:
        sys.path.insert(0, p)

import evaluation as ev  # noqa: E402

KEY_COLS = ["age", "job", "marital", "education", "contact", "month", "balance",
            "day", "pdays", "previous", "poutcome"]


def _group_metrics(df: pd.DataFrame, col: str) -> pd.DataFrame:
    rows = []
    for value, g in df.groupby(col, observed=False):
        y, p, s = g["y_true"], g["y_pred"], g["score"]
        tp = int(((y == 1) & (p == 1)).sum())
        fp = int(((y == 0) & (p == 1)).sum())
        fn = int(((y == 1) & (p == 0)).sum())
        tn = int(((y == 0) & (p == 0)).sum())
        row = {"group_by": col, "group": str(value), "clients": len(g),
               "actual_positives": int(y.sum()), "TP": tp, "FP": fp, "TN": tn, "FN": fn,
               "precision": tp / (tp + fp) if tp + fp else np.nan,
               "recall": tp / (tp + fn) if tp + fn else np.nan,
               "error_rate": (fp + fn) / len(g)}
        rows.append(row)
    return pd.DataFrame(rows).sort_values("clients", ascending=False)


def run_error_analysis() -> dict:
    ctx = ev.load_context()
    preds = pd.read_csv(ev.REPORTS_DIR / "test_predictions.csv")
    X_test = ctx["X_test"]
    for c in ["age", "job", "marital", "education", "contact", "month",
              "balance", "day", "pdays", "previous", "poutcome"]:
        if c not in preds.columns and c in X_test.columns:
            preds[c] = X_test[c].to_numpy()

    preds["outcome"] = np.where(
        (preds["y_true"] == 1) & (preds["y_pred"] == 1), "TP (correct yes)",
        np.where((preds["y_true"] == 0) & (preds["y_pred"] == 0), "TN (correct no)",
                 np.where((preds["y_true"] == 0) & (preds["y_pred"] == 1),
                          "FP (over-contacted)", "FN (missed subscriber)")))
    preds["outcome"].value_counts().to_csv(ev.REPORTS_DIR / "error_counts.csv")

    cols = ["score", "y_true", "y_pred", "outcome"] + KEY_COLS
    cols = [c for c in cols if c in preds.columns]
    for label, desc in [("FP (over-contacted)", "false_positives"),
                        ("FN (missed subscriber)", "false_negatives"),
                        ("TP (correct yes)", "true_positives")]:
        sub = preds.loc[preds["outcome"] == label, cols]
        sub.sort_values("score", ascending=(desc == "false_negatives")).head(30).to_csv(
            ev.REPORTS_DIR / f"{desc}_examples.csv", index=False)

    groups = pd.concat([
        _group_metrics(preds, "poutcome"), _group_metrics(preds, "job"),
        _group_metrics(preds, "contact"),
        _group_metrics(preds.assign(age_group=pd.cut(
            preds["age"], [0, 29, 44, 59, 200],
            labels=["<30", "30-44", "45-59", "60+"]).astype(str)), "age_group"),
    ], ignore_index=True)
    groups.to_csv(ev.REPORTS_DIR / "error_analysis_by_group.csv", index=False)

    fig, ax = plt.subplots(figsize=(9, 5))
    g = groups[groups["group_by"] == "poutcome"].sort_values("clients", ascending=False)
    x = np.arange(len(g))
    ax.bar(x - 0.2, g["FP"], 0.4, label="False positives")
    ax.bar(x + 0.2, g["FN"], 0.4, label="False negatives")
    ax.set_xticks(x, g["group"])
    ax.set(title="Errors by previous campaign outcome", ylabel="Clients")
    ax.legend()
    ev.VIZ_DIR.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(ev.VIZ_DIR / "errors_by_group.png", dpi=130, bbox_inches="tight")
    plt.close()

    counts = preds["outcome"].value_counts()
    big_fn = groups[(groups["group_by"] == "poutcome") & (groups["actual_positives"] >= 20)]
    top_missed = big_fn.sort_values("FN", ascending=False).head(3)
    patterns = "; ".join(
        f"{r.group} ({int(r.FN)} missed of {int(r.actual_positives)} actual subscribers, "
        f"support {int(r.clients)})" for r in top_missed.itertuples())
    text = f"""# Error analysis - final test set

| Outcome | Clients | Share |
|---|---:|---:|
| TP (correct yes) | {counts.get('TP (correct yes)', 0)} | {counts.get('TP (correct yes)', 0)/len(preds):.3f} |
| TN (correct no) | {counts.get('TN (correct no)', 0)} | {counts.get('TN (correct no)', 0)/len(preds):.3f} |
| FP (over-contacted) | {counts.get('FP (over-contacted)', 0)} | {counts.get('FP (over-contacted)', 0)/len(preds):.3f} |
| FN (missed subscriber) | {counts.get('FN (missed subscriber)', 0)} | {counts.get('FN (missed subscriber)', 0)/len(preds):.3f} |

Total incorrect: **{counts.get('FP (over-contacted)', 0) + counts.get('FN (missed subscriber)', 0)}**
of {len(preds)} clients.

## Patterns in misclassified clients
- False positives are clients scored >= 0.50 who did not subscribe; they cost contact time.
- False negatives are actual subscribers scored < 0.50; they are missed opportunities.
- By previous campaign outcome, the largest absolute miss counts: {patterns}.
- Recall and precision by job, contact channel, month and age group are in
  `error_analysis_by_group.csv`. Low-support groups have unstable rates and should not be
  over-interpreted.

These are descriptive associations in the test set, not causal findings. They are used to
understand errors only; no model or threshold was changed based on them.
"""
    (ev.REPORTS_DIR / "error_analysis_report.md").write_text(text, encoding="utf-8")
    print(text)
    return {"groups": groups, "counts": counts}


if __name__ == "__main__":
    run_error_analysis()
