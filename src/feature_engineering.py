"""Feature engineering catalogue and the before/after evidence.

The transformation itself is reused verbatim from ``m02_pipeline.engineer_features``
— the function the shipped model was trained with — so this module is the
*documentation and measurement* layer, not a second implementation.

Why reuse instead of rewrite: the saved pipeline stores a reference to that
function. Re-implementing it would silently change the meaning of the artifact.
"""
from __future__ import annotations

import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_validate

from src import cfg
from src.preprocessing import build_pipeline

import m02_pipeline as m2  # noqa: E402

# The single source of truth for the transformation.
engineer_features = m2.engineer_features
drop_leakage = m2.drop_leakage

ADDED_FEATURES = {
    "was_contacted_before": "1 if pdays > 0 (handles raw -1 and cleaned 0 encodings)",
    "previous_success": "1 if the previous campaign outcome was 'success'",
    "has_any_loan": "1 if the client has a housing loan OR a personal loan",
    "has_negative_balance": "1 if the account balance is negative (overdrawn)",
    "age_group": "ordinal band <30 / 30-44 / 45-59 / 60+",
}

MODIFIED_FEATURES = {
    "pdays": "never contacted (<= 0) -> NaN, then median imputation inside the pipeline",
    "balance": "signed log1p transform (heavy right tail and negative values)",
    "previous": "capped at 10 to limit outlier leverage",
}

REMOVED_FEATURES = {
    "duration": "measured during the call -> post-call leakage",
    "campaign": "contacts made during the current campaign -> not known beforehand",
    "previously_contacted": "Member 01's column; identical to was_contacted_before",
}

KEPT_FEATURES = {
    "month": "kept as a categorical level; forcing it numeric reduced CV ROC-AUC",
    "unknown": "a recorded category on job/education/contact/poutcome, not missing data",
}


def catalogue() -> pd.DataFrame:
    rows = []
    for name, reason in ADDED_FEATURES.items():
        rows.append({"action": "added", "feature": name, "detail": reason})
    for name, reason in MODIFIED_FEATURES.items():
        rows.append({"action": "modified", "feature": name, "detail": reason})
    for name, reason in REMOVED_FEATURES.items():
        rows.append({"action": "removed", "feature": name, "detail": reason})
    for name, reason in KEPT_FEATURES.items():
        rows.append({"action": "kept", "feature": name, "detail": reason})
    return pd.DataFrame(rows)


def compare_feature_sets(X_train: pd.DataFrame, y_train, folds: int = 3,
                         n_jobs: int = -1) -> pd.DataFrame:
    """Cross-validated effect of feature engineering, on the TRAIN split only.

    Compares the leakage-only baseline (``drop_leakage``) with the full engineered
    feature set for all three algorithms, using identical folds.
    """
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression

    estimators = {
        "LogisticRegression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "RandomForest": RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                               random_state=cfg.RANDOM_STATE, n_jobs=n_jobs),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            class_weight="balanced", random_state=cfg.RANDOM_STATE),
    }
    scoring = {"roc_auc": "roc_auc", "pr_auc": "average_precision",
               "f1": "f1", "recall": "recall"}
    cv = StratifiedKFold(folds, shuffle=True, random_state=cfg.RANDOM_STATE)

    frames = {}
    for label, use_fe in (("without_FE", False), ("with_FE", True)):
        rows = []
        for name, estimator in estimators.items():
            pipeline = build_pipeline(estimator, scale=cfg.SCALE_BY_MODEL[name], use_fe=use_fe)
            scores = cross_validate(pipeline, X_train, y_train, cv=cv, scoring=scoring,
                                    n_jobs=n_jobs)
            row = {"model": name}
            row.update({k: scores[f"test_{k}"].mean() for k in scoring})
            rows.append(row)
        frames[label] = pd.DataFrame(rows).set_index("model")

    out = pd.concat(frames, axis=1)
    for metric in scoring:
        out[("delta", metric)] = out[("with_FE", metric)] - out[("without_FE", metric)]
    return out


def feature_order_reference(X_train: pd.DataFrame) -> list[str]:
    """The raw column order the schema exposes to the UI."""
    return [c for c in X_train.columns
            if c not in cfg.LEAKAGE_COLS and c not in cfg.DERIVED_COLS]


__all__ = ["engineer_features", "drop_leakage", "catalogue", "compare_feature_sets",
           "feature_order_reference", "ADDED_FEATURES", "MODIFIED_FEATURES",
           "REMOVED_FEATURES", "KEPT_FEATURES"]
