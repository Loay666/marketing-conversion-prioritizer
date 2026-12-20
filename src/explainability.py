"""SHAP explainability (global + local), writing only to ``outputs/``.

Member 03's ``explainability.py`` is reused through :func:`src.evaluate.wire_member_modules`,
which redirects its artifact and figure paths to ``outputs/``. This module adds the
small helpers the Streamlit app and the notebook need.
"""
from __future__ import annotations

import argparse

import joblib
import numpy as np
import pandas as pd

from src import cfg


def _modules():
    from src.evaluate import wire_member_modules

    return wire_member_modules()


def artifact_path():
    return cfg.REPORTS_DIR / "shap_artifacts.joblib"


def load_artifact() -> dict:
    """Background sample + explainer metadata saved by Member 03's pipeline."""
    return joblib.load(artifact_path())


def local_explanation(model, row: pd.DataFrame, artifact: dict | None = None,
                      top_n: int = 12) -> pd.DataFrame:
    """Per-client SHAP contributions (positive pushes the score up)."""
    _, _, ex = _modules()
    artifact = artifact if artifact is not None else load_artifact()
    contributions, _, _, _ = ex.local_explanation(model, row, artifact, top_n=top_n)
    return contributions


def global_importance() -> pd.DataFrame:
    """Mean |SHAP| per encoded feature, ranked."""
    path = cfg.REPORTS_DIR / "global_feature_importance.csv"
    return pd.read_csv(path).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)


def explain_in_words(contributions: pd.DataFrame, top_n: int = 5) -> list[str]:
    """Turn the top SHAP contributions into plain-language sentences."""
    sentences = []
    for row in contributions.head(top_n).itertuples(index=False):
        direction = "raises" if row.shap_value > 0 else "lowers"
        feature = row.feature.replace("_", " ")
        sentences.append(f"{feature} {direction} the score (SHAP {row.shap_value:+.3f}).")
    return sentences


def explain_local_examples(artifact: dict | None = None) -> dict:
    """Save one true-positive and one false-positive local explanation.

    Corrects a bug in Member 03's ``explain_local`` (kept read-only): it picks the
    highest-scoring client overall for the "false positive" example, which is often a
    true subscriber — both waterfalls then show the same client. Here the false-positive
    example is the highest-scoring client who actually did **not** subscribe.
    """
    import matplotlib.pyplot as plt  # noqa: PLC0415

    ev, _, ex = _modules()
    ctx = ev.load_context()
    model, X_test, y_test = ctx["model"], ctx["X_test"], ctx["y_test"]
    artifact = artifact if artifact is not None else load_artifact()
    score = np.asarray(ev.scores_for(model, X_test))
    y = y_test.to_numpy()

    tp_idx = int(np.argmax(np.where(y == 1, score, -1.0)))
    fp_mask = (y == 0) & (score >= cfg.DECISION_THRESHOLD)
    fp_idx = int(np.argmax(np.where(fp_mask, score, -1.0))) if fp_mask.any() \
        else int(np.argmax(np.where(y == 0, score, -1.0)))

    cases = {
        "true_subscriber_high_score": (tp_idx, "shap_waterfall_true_positive.png",
                                       "true subscriber"),
        "high_score_non_subscriber": (fp_idx, "shap_waterfall_false_positive.png",
                                      "high-score non-subscriber (false positive)"),
    }
    out = {}
    for name, (idx, filename, label) in cases.items():
        contrib, values, arr_row, names = ex.local_explanation(model, X_test.iloc[[idx]],
                                                               artifact)
        contrib.insert(0, "client_row", int(idx))
        contrib.to_csv(cfg.REPORTS_DIR / f"local_explanation_{name}.csv", index=False)
        try:
            ex._waterfall(values, arr_row, names, artifact["base_value"], filename,
                          f"Local explanation - {label} (row {idx})")
        except Exception as exc:  # noqa: BLE001
            plt.close("all")
            print(f"Waterfall unavailable for {name} ({exc}); contribution table saved.")
        out[name] = contrib
    return out


def run_explainability() -> pd.DataFrame:
    """Global importance + beeswarm + local waterfalls. Writes only to ``outputs/``."""
    _, _, ex = _modules()
    artifact = ex.prepare_artifacts()
    importance = ex.explain_global(artifact)
    explain_local_examples(artifact)
    ex.write_interpretation(importance)
    return importance


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="SHAP global and local explanations")
    parser.parse_args(argv)
    importance = run_explainability()
    print("\nTop 10 encoded features by mean |SHAP|:")
    print(importance.head(10).round(4).to_string(index=False))
    print(f"\nFigures : {cfg.FIGURES_DIR.relative_to(cfg.ROOT)}/")
    print(f"Reports : {cfg.REPORTS_DIR.relative_to(cfg.ROOT)}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
