"""Preprocessing: imputation, encoding and scaling, all inside one Pipeline.

The actual transformers are reused from ``m02_pipeline`` (the module that trained
the shipped model), so training and inference can never drift apart. This module
adds the guard-rails the project was missing: an explicit leakage assertion and
human-readable inspection of the fitted preprocessing graph.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import cfg

import m02_pipeline as m2  # noqa: E402  (read-only reuse)

# Public re-exports -- one implementation, used by training, evaluation, XAI and the app.
build_preprocessor = m2.build_preprocessor
build_pipeline = m2.build_pipeline


class LeakageError(ValueError):
    """Raised when a post-call column reaches the feature matrix."""


def leakage_guard(X: pd.DataFrame) -> pd.DataFrame:
    """Fail loudly if a post-call column survived feature engineering.

    ``duration`` is measured during the call and ``campaign`` counts contacts made
    during the current campaign; using either would make the offline metric look
    excellent and the deployed model useless.
    """
    offending = [c for c in cfg.LEAKAGE_COLS if c in X.columns]
    if offending:
        raise LeakageError(
            f"Post-call columns present in the feature matrix: {offending}. "
            "They must be dropped before training or prediction."
        )
    return X


def transform_features(pipeline, X: pd.DataFrame) -> pd.DataFrame:
    """Apply only the feature-engineering step of a fitted pipeline."""
    return pipeline.named_steps["fe"].transform(X)


def encoded_matrix(pipeline, X: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Return the numeric matrix the estimator actually sees, plus column names.

    Used by the explainability module so SHAP attributions refer to real model
    inputs instead of raw columns.
    """
    features = transform_features(pipeline, X)
    matrix = np.asarray(pipeline.named_steps["pre"].transform(features))
    names = [n.split("__", 1)[-1] for n in pipeline.named_steps["pre"].get_feature_names_out()]
    return matrix, names


def describe_steps() -> pd.DataFrame:
    """Describe the preprocessing graph for the docs and the app."""
    return pd.DataFrame(
        [
            {"step": "fe", "transformer": "FunctionTransformer(m02_pipeline.engineer_features)",
             "learned_from_data": "no (stateless, row-wise)",
             "purpose": "derived flags, signed-log balance, pdays recoding, age bands"},
            {"step": "pre.num.imputer", "transformer": "SimpleImputer(strategy='median')",
             "learned_from_data": "yes (train only)",
             "purpose": "fill pdays for never-contacted clients"},
            {"step": "pre.num.scaler", "transformer": "StandardScaler (linear model only)",
             "learned_from_data": "yes (train only)", "purpose": "put coefficients on one scale"},
            {"step": "pre.cat.imputer", "transformer": "SimpleImputer(strategy='most_frequent')",
             "learned_from_data": "yes (train only)", "purpose": "defensive; no NaNs expected"},
            {"step": "pre.cat.onehot", "transformer": "OneHotEncoder(handle_unknown='ignore')",
             "learned_from_data": "yes (train only)",
             "purpose": "categorical levels; unseen levels at inference are ignored safely"},
        ]
    )


__all__ = ["build_preprocessor", "build_pipeline", "LeakageError", "leakage_guard",
           "transform_features", "encoded_matrix", "describe_steps"]
