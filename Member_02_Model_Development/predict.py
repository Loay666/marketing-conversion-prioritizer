"""Member 02 - model loading and prediction function (used by Streamlit / app.py).

    from Member_02_Model_Development.predict import predict_client, predict_batch

The saved pipeline contains ALL preprocessing, so input = raw client fields.
The score is a RANKING score (class_weight shifts probabilities); do not present
it as a calibrated probability.
"""
from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:  # needed so joblib can unpickle m02_pipeline functions
    sys.path.insert(0, str(HERE))

MODEL_PATH = HERE / "models" / "best_model.joblib"
SCHEMA_PATH = HERE / "models" / "input_schema.json"


@lru_cache(maxsize=1)
def load_model(path: str | None = None):
    return joblib.load(path or MODEL_PATH)


@lru_cache(maxsize=1)
def load_schema() -> dict:
    with open(SCHEMA_PATH, encoding="utf-8") as f:
        return json.load(f)


def validate_input(df: pd.DataFrame, strict: bool = True) -> tuple[list[str], list[str]]:
    """Return (errors, warnings). Errors must block prediction."""
    schema, errors, warnings = load_schema(), [], []
    feats = schema["features"]
    missing = [c for c in feats if c not in df.columns]
    if missing:
        errors.append(f"Missing fields: {missing}")
    for c in schema["ignored_if_present"]:
        if c in df.columns:
            warnings.append(f"'{c}' is ignored (known only after the call).")
    for c, spec in feats.items():
        if c not in df.columns:
            continue
        col = df[c]
        if spec["type"] == "numeric":
            num = pd.to_numeric(col, errors="coerce")
            bad = num.isna() & col.notna()
            if bad.any():
                errors.append(f"'{c}' must be numeric.")
            if num.isna().any() and c != "pdays":
                errors.append(f"'{c}' is required.")
            out = ((num < spec["min"]) | (num > spec["max"])).fillna(False)
            if out.any():
                warnings.append(f"'{c}' outside the training range "
                                f"[{spec['min']:.0f}, {spec['max']:.0f}].")
        else:
            unseen = sorted(set(col.dropna().astype(str)) - set(spec["allowed"]))
            if col.isna().any():
                errors.append(f"'{c}' is required.")
            if unseen:
                (errors if strict else warnings).append(
                    f"'{c}' has unknown values {unseen}; allowed: {spec['allowed']}")
    return errors, warnings


def _to_frame(data) -> pd.DataFrame:
    return pd.DataFrame([data]) if isinstance(data, dict) else pd.DataFrame(data).copy()


def predict_batch(data, strict: bool = True) -> pd.DataFrame:
    """Score many clients. Adds `score`, `rank` (1 = contact first) and `priority`."""
    df = _to_frame(data)
    errors, _ = validate_input(df, strict)
    if errors:
        raise ValueError(" | ".join(errors))
    cols = list(load_schema()["features"])
    extra = [c for c in df.columns if c not in cols]  # e.g. duration -> dropped by the pipeline
    score = load_model().predict_proba(df[cols + extra])[:, 1]
    out = df.copy()
    out["score"] = score
    out["rank"] = out["score"].rank(ascending=False, method="first").astype(int)
    # Fixed, deterministic bands (quantiles break for tiny batches with tied scores).
    out["priority"] = pd.cut(out["score"], [-np.inf, 0.25, 0.5, np.inf],
                             labels=["Low", "Medium", "High"])
    return out.sort_values("rank")


def predict_client(record: dict, threshold: float = 0.5, strict: bool = True) -> dict:
    """Score one client. Returns label, score, and any validation warnings."""
    df = _to_frame(record)
    errors, warnings = validate_input(df, strict)
    if errors:
        raise ValueError(" | ".join(errors))
    cols = list(load_schema()["features"])
    score = float(load_model().predict_proba(df[cols])[0, 1])
    return {"prediction": "yes" if score >= threshold else "no",
            "score": score, "threshold": threshold, "warnings": warnings,
            "note": "Score is for ranking clients, not a calibrated probability."}


if __name__ == "__main__":
    example = {"age": 40, "job": "technician", "marital": "married", "education": "secondary",
               "default": "no", "balance": 800, "housing": "yes", "loan": "no",
               "contact": "cellular", "day": 15, "month": "may", "pdays": 0, "previous": 0,
               "poutcome": "unknown"}
    print(predict_client(example))
