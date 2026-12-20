"""Prediction API for the saved pipeline (single client and batch).

This is a thin adapter around Member 02's ``predict.py``: the validation rules and
the scoring logic already exist and are reused verbatim — only the artifact paths
are redirected to the root ``models/`` folder so the root pipeline owns the
shipped artifact.

Public API
----------
``load_model()`` / ``load_schema()`` / ``load_operating_point()``
``validate_input(df)``        -> (errors, warnings)
``predict_client(record)``    -> dict
``predict_batch(data)``       -> DataFrame sorted by rank
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src import cfg

import predict as _m2_predict  # noqa: E402  (Member 02, read-only reuse)

# Point the reused module at the root artifacts.
_m2_predict.MODEL_PATH = Path(cfg.MODEL_PATH)
_m2_predict.SCHEMA_PATH = Path(cfg.SCHEMA_PATH)

load_model = _m2_predict.load_model
load_schema = _m2_predict.load_schema
validate_input = _m2_predict.validate_input
predict_client = _m2_predict.predict_client
predict_batch = _m2_predict.predict_batch


def load_info() -> dict:
    """Model metadata written by ``src/train.py``."""
    return json.loads(Path(cfg.MODEL_INFO_PATH).read_text(encoding="utf-8"))


def load_operating_point() -> dict:
    """Train-OOF threshold study written by ``src/train.py``."""
    return json.loads(Path(cfg.OPERATING_POINT_PATH).read_text(encoding="utf-8"))


def priority_band(score: float) -> str:
    """Relative priority band. Scores are ranking scores, not probabilities."""
    low, high = cfg.PRIORITY_BANDS
    if score >= high:
        return "High"
    if score >= low:
        return "Medium"
    return "Low"


def client_template(schema: dict | None = None) -> dict:
    """A valid default client (training medians and first allowed level)."""
    schema = schema or load_schema()
    record = {}
    for name, spec in schema["features"].items():
        record[name] = spec["median"] if spec["type"] == "numeric" else spec["allowed"][0]
    return record


def score_frame(frame: pd.DataFrame, threshold: float | None = None) -> pd.DataFrame:
    """Score a raw client frame and return it with ``score``/``priority`` columns."""
    schema = load_schema()
    columns = list(schema["features"])
    extra = [c for c in frame.columns if c not in columns]
    scores = load_model().predict_proba(frame[columns + extra])[:, 1]
    out = frame.copy()
    out["score"] = scores
    out["rank"] = out["score"].rank(ascending=False, method="first").astype(int)
    out["priority"] = [priority_band(s) for s in scores]
    if threshold is not None:
        out["prediction"] = ["yes" if s >= threshold else "no" for s in scores]
    return out.sort_values("rank")


__all__ = ["load_model", "load_schema", "load_info", "load_operating_point",
           "validate_input", "predict_client", "predict_batch", "priority_band",
           "client_template", "score_frame"]
