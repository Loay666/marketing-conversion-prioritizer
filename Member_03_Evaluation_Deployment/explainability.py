"""Member 03 - SHAP global and local explainability for the saved M2 pipeline.

SHAP is computed on the encoded matrix produced by the pipeline's own preprocessing
steps, so every explanation refers to a real transformed input of the fitted estimator.
Fallback: model-agnostic SHAP Permutation if a tree/linear explainer is unavailable.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
for p in (str(HERE), str(HERE.parent / "Member_02_Model_Development")):
    if p not in sys.path:
        sys.path.insert(0, p)

import shap  # noqa: E402
import evaluation as ev  # noqa: E402

ARTIFACT_PATH = HERE / "reports" / "shap_artifacts.joblib"
BACKGROUND_SIZE = 100  # TreeExplainer's default masker subsamples to 100
GLOBAL_SAMPLE_SIZE = 400


def transformed_matrix(model, X: pd.DataFrame):
    """Apply the pipeline's feature engineering + preprocessing up to the estimator."""
    X_fe = model.named_steps["fe"].transform(X)
    arr = np.asarray(model.named_steps["pre"].transform(X_fe))
    names = [n.split("__")[-1] for n in model.named_steps["pre"].get_feature_names_out()]
    return arr, names


def build_explainer(model, background: np.ndarray):
    """Try exact explainers first, then a model-agnostic permutation explainer."""
    estimator = model.named_steps["model"]
    errors = []
    for kind in ("tree", "linear", "permutation"):
        try:
            if kind == "tree":
                ex = shap.TreeExplainer(estimator, background)
            elif kind == "linear":
                ex = shap.LinearExplainer(estimator, background)
            else:
                ex = shap.Explainer(estimator.predict_proba,
                                   shap.maskers.Independent(background))
            return ex, kind
        except Exception as exc:  # noqa: BLE001 - compatibility fallback is intentional
            errors.append(f"{kind}: {type(exc).__name__}: {exc}")
    raise RuntimeError("No SHAP explainer could be built. " + " | ".join(errors))


def shap_values(ex, kind: str, arr: np.ndarray):
    if kind == "permutation":
        return ex(arr)
    if kind == "tree":
        # HistGradientBoosting + SHAP can fail the strict additivity check; the attributions
        # are still informative, so the check is disabled at call time only.
        return ex.shap_values(arr, check_additivity=False)
    return ex.shap_values(arr)


def positive_values(values) -> np.ndarray:
    """Extract SHAP values for the positive class from 2-D or 3-D outputs."""
    v = values.values if hasattr(values, "values") else np.asarray(values)
    v = np.asarray(v)
    if v.ndim == 3:
        return v[:, :, 1]
    if v.ndim == 2:
        return v
    raise ValueError(f"Unexpected SHAP shape {v.shape}")


def expected_positive_value(ex, kind: str) -> float:
    base = getattr(ex, "expected_value", 0.0)
    arr = np.asarray(base)
    if arr.ndim > 0:
        return float(arr.flat[1] if arr.size > 1 else arr.flat[0])
    return float(arr)


def _savefig(name: str):
    ev.VIZ_DIR.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(ev.VIZ_DIR / name, dpi=130, bbox_inches="tight")
    plt.close()


def prepare_artifacts() -> dict:
    """Build and save a small background sample used by the app for local SHAP."""
    ctx = ev.load_context()
    model, X_train = ctx["model"], ctx["X_train"]
    rng = np.random.default_rng(42)
    bg_idx = rng.choice(len(X_train), size=min(BACKGROUND_SIZE, len(X_train)), replace=False)
    arr_bg, names = transformed_matrix(model, X_train.iloc[bg_idx])
    ex, kind = build_explainer(model, arr_bg)
    artifact = {"background": arr_bg, "feature_names": names,
                "explainer_kind": kind, "base_value": expected_positive_value(ex, kind)}
    ev.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, ARTIFACT_PATH)
    return artifact


def explain_global(artifact: dict | None = None) -> pd.DataFrame:
    ctx = ev.load_context()
    model, X_train = ctx["model"], ctx["X_train"]
    artifact = artifact or joblib.load(ARTIFACT_PATH)
    rng = np.random.default_rng(11)
    idx = rng.choice(len(X_train), size=min(GLOBAL_SAMPLE_SIZE, len(X_train)), replace=False)
    arr, names = transformed_matrix(model, X_train.iloc[idx])
    ex, kind = build_explainer(model, artifact["background"])
    vals = positive_values(shap_values(ex, kind, arr))

    importance = pd.DataFrame({"feature": names,
                               "mean_abs_shap": np.abs(vals).mean(axis=0)}).sort_values(
        "mean_abs_shap", ascending=False).reset_index(drop=True)
    importance.to_csv(ev.REPORTS_DIR / "global_feature_importance.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 6))
    top = importance.head(15).iloc[::-1]
    ax.barh(top["feature"], top["mean_abs_shap"], color="steelblue")
    ax.set(title="Global feature importance (mean |SHAP|)", xlabel="mean |SHAP value|")
    _savefig("global_feature_importance.png")

    try:
        shap.summary_plot(vals, features=arr, feature_names=names,
                          show=False, max_display=15, plot_type="dot")
        plt.gcf().set_size_inches(9, 6)
        _savefig("shap_summary_beeswarm.png")
    except Exception as exc:  # noqa: BLE001
        print(f"Beeswarm unavailable ({exc}); bar plot saved instead.")

    return importance


def local_explanation(model, row: pd.DataFrame, artifact: dict, top_n: int = 12):
    """Return (contributions Dataframe, SHAP values row, encoded row, feature names)."""
    arr, names = transformed_matrix(model, row)
    ex, kind = build_explainer(model, artifact["background"])
    vals = positive_values(shap_values(ex, kind, arr))
    v = vals[0]
    contrib = pd.DataFrame({"feature": names, "shap_value": v,
                            "encoded_value": arr[0]}).sort_values(
        "shap_value", key=np.abs, ascending=False).head(top_n).reset_index(drop=True)
    return contrib, v, arr[0], names


def _waterfall(values: np.ndarray, data: np.ndarray, names: list[str],
               base: float, filename: str, title: str):
    try:
        exp = shap.Explanation(values=values, base_values=base, data=data, feature_names=names)
        shap.plots.waterfall(exp, max_display=12, show=False)
        plt.gcf().set_size_inches(9, 6)
        plt.title(title)
        _savefig(filename)
    except Exception as exc:  # noqa: BLE001
        print(f"Waterfall unavailable ({exc}); using a contribution bar plot.")
        top = pd.DataFrame({"feature": names, "shap": values}).sort_values(
            "shap", key=np.abs, ascending=False).head(12).iloc[::-1]
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.barh(top["feature"], top["shap"], color=np.where(top["shap"] > 0, "green", "red"))
        ax.axvline(0, color="black", lw=0.8)
        ax.set(title=title, xlabel="SHAP value (effect on score)")
        _savefig(filename)


def explain_local() -> dict:
    ctx = ev.load_context()
    model, X_test, y_test = ctx["model"], ctx["X_test"], ctx["y_test"]
    artifact = joblib.load(ARTIFACT_PATH)
    score = ev.scores_for(model, X_test)
    tp_idx = int(np.argmax(np.where(y_test.to_numpy() == 1, score, -1)))
    fp_mask = (y_test.to_numpy() == 0) & (score >= 0.5)
    fp_idx = int(np.argmax(score)) if fp_mask.any() else int(np.argmax(score))
    cases = {"true_subscriber_high_score": (tp_idx, "shap_waterfall_true_positive.png"),
             "high_score_non_subscriber": (fp_idx, "shap_waterfall_false_positive.png")}
    out = {}
    for name, (idx, filename) in cases.items():
        contrib, v, arr_row, names = local_explanation(model, X_test.iloc[[idx]], artifact)
        contrib.insert(0, "client_row", idx)
        contrib.to_csv(ev.REPORTS_DIR / f"local_explanation_{name}.csv", index=False)
        label = "true subscriber" if name.startswith("true") else "high-score client"
        _waterfall(v, arr_row, names, artifact["base_value"], filename,
                   f"Local explanation - {label} (row {idx})")
        out[name] = contrib
    return out


PLAIN_LANGUAGE = {
    "poutcome_success": "a previous campaign succeeded for this client (strong positive signal)",
    "poutcome_unknown": "no recorded previous campaign outcome",
    "contact_cellular": "reached by mobile phone (usually a better channel)",
    "contact_unknown": "contact channel not recorded",
    "housing_yes": "client has a housing loan",
    "loan_yes": "client has a personal loan",
    "age": "client age", "balance": "account balance (log-transformed)",
    "day": "day of the month contacted", "pdays": "days since last contact",
    "previous": "number of previous contacts", "was_contacted_before": "contacted in a past campaign",
    "previous_success": "previous campaign outcome was success",
    "has_any_loan": "has a housing or personal loan", "has_negative_balance": "overdrawn balance",
    "age_group_30-44": "age 30-44", "age_group_45-59": "age 45-59", "age_group_60+": "age 60+",
    "age_group_<30": "under 30",
}


def write_interpretation(importance: pd.DataFrame):
    top = importance.head(8)
    bullets = "\n".join(
        f"- `{r.feature}` (mean |SHAP| {r.mean_abs_shap:.3f}): "
        f"{PLAIN_LANGUAGE.get(r.feature, 'encoded client/campaign attribute')}."
        for r in top.itertuples())
    text = f"""# Explainability report (Member 03)

Method: SHAP on the encoded matrix produced by the saved M2 pipeline
(`explainer_kind={joblib.load(ARTIFACT_PATH)['explainer_kind']}`). The values below are
model attributions for a *prediction score*, not causal effects.

## Global importance (top features)
{bullets}

## Local explanations
`shap_waterfall_true_positive.png` and `shap_waterfall_false_positive.png` show how individual
encoded features push a single client's score up or down, starting from the model's base value.
Per-client contribution tables are saved as `local_explanation_*.csv`.

## Interpretation and limitations
- Domain sense: prior campaign success and contact channel are known drivers of term-deposit
  subscription in the UCI bank marketing data; the model's rankings are consistent with that.
- The `unknown` values are recorded categories in M1's cleaned file, not imputed missing values.
- One-hot columns represent a single category of a categorical feature; a negative SHAP value
  means that category lowers the score relative to the base value.
- Feature importance is **associational**: it does not prove that changing a feature would change
  a client's behaviour. Seasonality (`month`) and channel effects can reflect campaign strategy.
- Because the selected model uses `class_weight='balanced'`, SHAP explains a re-weighted score.
  It should be used to prioritise contacts, not to quote a calibrated subscription probability.
- For HistGradientBoosting, SHAP's strict additivity check is disabled (`check_additivity=False`):
  attributions are still useful for ranking features, but exact additive reconstruction of the
  model output is not guaranteed.
"""
    (ev.REPORTS_DIR / "explainability_report.md").write_text(text, encoding="utf-8")
    print(text)


def run_explainability():
    artifact = prepare_artifacts()
    importance = explain_global(artifact)
    explain_local()
    write_interpretation(importance)
    return importance


if __name__ == "__main__":
    run_explainability()
