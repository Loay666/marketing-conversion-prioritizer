"""Preprocessing and feature engineering: leakage guards, pipeline shape, transforms."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src import cfg, feature_engineering as fe, preprocessing as pp


# --------------------------------------------------------------------- leakage guard
def test_leakage_guard_rejects_duration():
    frame = pd.DataFrame({"age": [30], "duration": [120]})
    with pytest.raises(pp.LeakageError):
        pp.leakage_guard(frame)


def test_leakage_guard_rejects_campaign():
    frame = pd.DataFrame({"age": [30], "campaign": [2]})
    with pytest.raises(pp.LeakageError):
        pp.leakage_guard(frame)


def test_leakage_guard_accepts_clean_features():
    frame = pd.DataFrame({"age": [30], "job": ["admin."]})
    assert pp.leakage_guard(frame) is frame


# ----------------------------------------------------------------- feature engineering
def test_feature_engineering_adds_documented_features(split):
    X_train = split[0]
    engineered = fe.engineer_features(X_train)
    for column in fe.ADDED_FEATURES:
        assert column in engineered.columns, column
    for column in fe.REMOVED_FEATURES:
        assert column not in engineered.columns, column


def test_feature_engineering_is_stateless(split):
    X_train, X_test = split[0], split[1]
    one = fe.engineer_features(X_train.head(50))
    two = fe.engineer_features(X_train.head(50))
    pd.testing.assert_frame_equal(one, two)
    # transforming the test split uses nothing learned from the train split
    assert list(fe.engineer_features(X_test.head(10)).columns) == list(one.columns)


def test_pdays_recoding_handles_both_encodings():
    raw = pd.DataFrame({"age": [40, 41], "pdays": [-1, 30], "balance": [0, 100],
                        "previous": [0, 1], "poutcome": ["unknown", "success"],
                        "housing": ["no", "yes"], "loan": ["no", "no"]})
    out = fe.engineer_features(raw)
    assert out.loc[0, "was_contacted_before"] == 0
    assert out.loc[1, "was_contacted_before"] == 1
    assert np.isnan(out.loc[0, "pdays"])  # never contacted -> NaN -> imputed later
    assert out.loc[1, "pdays"] == 30


def test_balance_is_signed_log_transformed():
    raw = pd.DataFrame({"age": [40, 40], "balance": [-1000, 1000], "pdays": [0, 0],
                        "previous": [0, 0], "poutcome": ["unknown", "unknown"],
                        "housing": ["no", "no"], "loan": ["no", "no"]})
    out = fe.engineer_features(raw)
    assert out.loc[0, "balance"] < 0 < out.loc[1, "balance"]
    assert out.loc[0, "balance"] == pytest.approx(-np.log1p(1000))
    assert out.loc[0, "has_negative_balance"] == 1
    assert out.loc[1, "has_negative_balance"] == 0


def test_catalogue_documents_every_action():
    table = fe.catalogue()
    assert set(table["action"]) == {"added", "modified", "removed", "kept"}
    assert "duration" in set(table["feature"])
    assert "was_contacted_before" in set(table["feature"])


def test_feature_order_reference_matches_schema(schema, split):
    reference = fe.feature_order_reference(split[0])
    assert reference == list(schema["features"].keys())
    assert len(reference) == 14


# ----------------------------------------------------------------------- preprocessing
def test_build_pipeline_structure():
    from sklearn.linear_model import LogisticRegression

    pipeline = pp.build_pipeline(LogisticRegression(), scale=True, use_fe=True)
    assert isinstance(pipeline, Pipeline)
    assert list(pipeline.named_steps) == ["fe", "pre", "model"]


def test_pipeline_accepts_raw_rows_and_returns_valid_scores(split, model):
    X_test = split[1]
    scores = model.predict_proba(X_test.head(20))
    assert scores.shape == (20, 2)
    assert np.allclose(scores.sum(axis=1), 1.0)
    assert ((scores >= 0) & (scores <= 1)).all()


def test_encoded_matrix_matches_estimator_input(split, model):
    matrix, names = pp.encoded_matrix(model, split[1].head(5))
    assert matrix.shape[0] == 5
    assert matrix.shape[1] == len(names)
    assert len(names) == len(set(names))
    assert "duration" not in " ".join(names)
    assert "campaign" not in " ".join(names)


def test_no_leakage_columns_in_encoded_matrix(split, model):
    _, names = pp.encoded_matrix(model, split[1].head(200))
    joined = " ".join(names)
    assert "duration" not in joined
    assert "campaign" not in joined


def test_preprocessing_is_fitted_on_train_only(split):
    """A fresh pipeline must not see test statistics: fit on train, transform test."""
    from sklearn.linear_model import LogisticRegression

    X_train, X_test, y_train, _ = split
    pipeline = pp.build_pipeline(LogisticRegression(max_iter=1000), scale=True)
    pipeline.fit(X_train.head(500), y_train.head(500))
    assert pipeline.predict_proba(X_test.head(5)).shape == (5, 2)


def test_unknown_category_at_inference_is_ignored(split, model):
    frame = split[1].head(2).copy()
    frame.loc[frame.index[0], "job"] = "astronaut"  # never seen in training
    scores = model.predict_proba(frame)
    assert np.isfinite(scores).all()


def test_describe_steps_lists_the_pipeline():
    steps = pp.describe_steps()
    assert len(steps) == 5
    assert set(steps["learned_from_data"]) == {"yes (train only)", "no (stateless, row-wise)"}


def test_scaler_only_used_for_linear_model(split):
    from sklearn.linear_model import LogisticRegression

    scaled = pp.build_pipeline(LogisticRegression(), scale=True)
    unscaled = pp.build_pipeline(LogisticRegression(), scale=False)

    def numeric_steps(pipeline):
        pre = pipeline.named_steps["pre"]
        return dict((name, transformer) for name, transformer, _ in pre.transformers)["num"].named_steps

    assert isinstance(numeric_steps(scaled)["scaler"], StandardScaler)
    assert numeric_steps(unscaled)["scaler"] == "passthrough"
