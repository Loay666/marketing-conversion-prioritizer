"""Prediction API: validation, scoring, ranking, determinism and error handling."""
from __future__ import annotations

import pandas as pd
import pytest

from src import cfg
from src import explainability as xai
from src import predict as predict_api


# ----------------------------------------------------------------------- happy path
def test_predict_client_returns_expected_contract(sample_record):
    result = predict_api.predict_client(sample_record)
    assert set(result) >= {"prediction", "score", "threshold", "warnings", "note"}
    assert result["prediction"] in {"yes", "no"}
    assert 0.0 <= result["score"] <= 1.0
    assert result["threshold"] == 0.5
    assert "not a calibrated probability" in result["note"]


def test_prediction_follows_the_threshold(sample_record):
    score = predict_api.predict_client(sample_record)["score"]
    below = predict_api.predict_client(sample_record, threshold=max(0.0, score - 0.01))
    above = predict_api.predict_client(sample_record, threshold=min(1.0, score + 0.01))
    assert below["prediction"] == "yes"
    assert above["prediction"] == "no"


def test_prediction_is_deterministic(sample_record):
    first = predict_api.predict_client(sample_record)["score"]
    second = predict_api.predict_client(sample_record)["score"]
    assert first == second


def test_column_order_does_not_change_the_score(sample_record):
    forward = predict_api.predict_client(dict(sample_record))["score"]
    reversed_record = dict(reversed(list(sample_record.items())))
    backward = predict_api.predict_client(reversed_record)["score"]
    assert forward == pytest.approx(backward, abs=1e-12)


def test_predict_batch_ranks_and_labels(split, schema):
    batch = split[1].head(30)
    scored = predict_api.predict_batch(batch, strict=False)
    assert len(scored) == 30
    assert scored["rank"].tolist() == list(range(1, 31))
    assert scored["score"].is_monotonic_decreasing
    assert set(scored["priority"]) <= {"Low", "Medium", "High"}
    assert scored["score"].between(0, 1).all()


def test_predict_batch_accepts_a_single_dict(sample_record):
    scored = predict_api.predict_batch(sample_record)
    assert len(scored) == 1
    assert scored.iloc[0]["rank"] == 1


def test_score_frame_uses_requested_threshold(split):
    batch = split[1].head(50)
    strict = predict_api.score_frame(batch, threshold=0.95)
    loose = predict_api.score_frame(batch, threshold=0.05)
    assert (strict["prediction"] == "yes").sum() <= (loose["prediction"] == "yes").sum()


# ------------------------------------------------------------------------ validation
def test_missing_field_is_rejected(sample_record):
    broken = dict(sample_record)
    broken.pop("age")
    with pytest.raises(ValueError, match="Missing fields"):
        predict_api.predict_client(broken)


def test_non_numeric_value_is_rejected(sample_record):
    broken = dict(sample_record, age="forty")
    with pytest.raises(ValueError, match="must be numeric"):
        predict_api.predict_client(broken)


def test_unknown_category_is_rejected_in_strict_mode(sample_record):
    broken = dict(sample_record, job="astronaut")
    with pytest.raises(ValueError, match="unknown values"):
        predict_api.predict_client(broken, strict=True)


def test_unknown_category_only_warns_in_non_strict_mode(sample_record):
    broken = dict(sample_record, job="astronaut")
    errors, warnings = predict_api.validate_input(pd.DataFrame([broken]), strict=False)
    assert errors == []
    assert any("unknown values" in w for w in warnings)


def test_out_of_training_range_only_warns(sample_record):
    extreme = dict(sample_record, age=120)
    errors, warnings = predict_api.validate_input(pd.DataFrame([extreme]))
    assert errors == []
    assert any("outside the training range" in w for w in warnings)


def test_post_call_columns_are_ignored_with_a_warning(split):
    batch = split[1].head(3).copy()
    batch["duration"] = 999
    batch["campaign"] = 5
    errors, warnings = predict_api.validate_input(batch, strict=False)
    assert errors == []
    assert any("duration" in w for w in warnings)
    scored = predict_api.predict_batch(batch, strict=False)
    assert len(scored) == 3


def test_duration_does_not_change_the_score(split):
    """A post-call column must have zero influence on the prediction."""
    batch = split[1].head(5).copy()
    clean = predict_api.score_frame(batch)["score"].to_numpy()
    batch["duration"] = [1, 500, 3000, 60, 900]
    dirty = predict_api.score_frame(batch)["score"].to_numpy()
    assert (clean == dirty).all()


def test_empty_batch_is_rejected(sample_record):
    with pytest.raises(ValueError):
        predict_api.predict_client({})


# --------------------------------------------------------------------------- helpers
def test_priority_band_boundaries():
    assert predict_api.priority_band(0.10) == "Low"
    assert predict_api.priority_band(0.25) == "Medium"
    assert predict_api.priority_band(0.50) == "High"
    assert predict_api.priority_band(0.99) == "High"


def test_client_template_matches_schema(schema):
    template = predict_api.client_template(schema)
    assert list(template) == list(schema["features"])
    errors, _ = predict_api.validate_input(pd.DataFrame([template]))
    assert errors == []


def test_metadata_loaders():
    info = predict_api.load_info()
    operating = predict_api.load_operating_point()
    assert info["best_model"] == "HistGradientBoosting"
    assert operating["threshold"] > 0


# ------------------------------------------------------------------------- XAI linkage
def test_local_explanation_matches_prediction(sample_record):
    """Local SHAP must be available for a scored client and return finite values."""
    contributions = xai.local_explanation(predict_api.load_model(),
                                          pd.DataFrame([sample_record]), top_n=8)
    assert len(contributions) == 8
    assert {"feature", "shap_value", "encoded_value"} <= set(contributions.columns)
    assert contributions["shap_value"].notna().all()
    assert contributions["shap_value"].abs().is_monotonic_decreasing
    sentences = xai.explain_in_words(contributions, top_n=3)
    assert len(sentences) == 3
    assert all("score" in s for s in sentences)


def test_saved_local_examples_are_distinct_and_correct():
    """The true-positive and false-positive waterfalls must show two different clients,
    and the 'false positive' example must actually be a non-subscriber."""
    predictions = pd.read_csv(cfg.REPORTS_DIR / "test_predictions.csv")
    tp = pd.read_csv(cfg.REPORTS_DIR / "local_explanation_true_subscriber_high_score.csv")
    fp = pd.read_csv(cfg.REPORTS_DIR / "local_explanation_high_score_non_subscriber.csv")
    tp_row, fp_row = int(tp["client_row"].iloc[0]), int(fp["client_row"].iloc[0])
    assert tp_row != fp_row
    assert predictions.iloc[tp_row]["y_true"] == 1
    assert predictions.iloc[fp_row]["y_true"] == 0
    assert predictions.iloc[fp_row]["score"] >= cfg.DECISION_THRESHOLD
    assert (cfg.FIGURES_DIR / "shap_waterfall_true_positive.png").is_file()
    assert (cfg.FIGURES_DIR / "shap_waterfall_false_positive.png").is_file()


def test_global_importance_is_available():
    importance = xai.global_importance()
    assert importance.iloc[0]["feature"] == "contact_unknown"
    assert importance.iloc[0]["mean_abs_shap"] > importance.iloc[1]["mean_abs_shap"]
