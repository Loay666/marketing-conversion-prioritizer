"""Data loading, dataset integrity and data-quality checks."""
from __future__ import annotations

import pandas as pd
import pytest

from src import cfg, data_loader


def test_dataset_is_found():
    path = data_loader.dataset_path()
    assert path.is_file()
    assert path.name in {"bank_marketing_cleaned.xlsx", "bank_marketing_cleaned.csv",
                         "bank-full.csv"}


def test_clean_frame_shape_and_columns(clean_frame):
    assert clean_frame.shape == (45211, 18)
    for column in ["age", "job", "balance", "pdays", "previous", "poutcome", cfg.TARGET]:
        assert column in clean_frame.columns
    assert cfg.TARGET in clean_frame.columns


def test_target_is_binary_with_expected_balance(clean_frame):
    counts = clean_frame[cfg.TARGET].value_counts().to_dict()
    assert counts == {"no": 39922, "yes": 5289}
    assert len(clean_frame) == 45211


def test_xy_encoding():
    X, y = data_loader.load_xy()
    assert set(y.unique()) == {0, 1}
    assert y.dtype.kind in "iu"
    assert cfg.TARGET not in X.columns
    assert len(X) == len(y) == 45211
    assert y.mean() == pytest.approx(5289 / 45211)


def test_no_missing_values_and_no_duplicates(clean_frame):
    assert int(clean_frame.isna().sum().sum()) == 0
    assert int(clean_frame.duplicated().sum()) == 0


def test_unknown_is_a_recorded_category_not_missing(clean_frame):
    for column in ["job", "education", "contact", "poutcome"]:
        assert (clean_frame[column].astype(str) == "unknown").any()
    # "unknown" must survive as a string, never as NaN
    assert clean_frame.isna().sum().sum() == 0


def test_pdays_uses_zero_for_never_contacted(clean_frame):
    assert clean_frame["pdays"].min() == 0
    assert (clean_frame["pdays"] == 0).mean() > 0.7


def test_split_is_stratified_and_disjoint(split):
    X_train, X_test, y_train, y_test = split
    assert len(X_train) == 36168
    assert len(X_test) == 9043
    assert len(X_train) + len(X_test) == 45211
    assert y_train.mean() == pytest.approx(0.11695, abs=1e-3)
    assert y_test.mean() == pytest.approx(0.11695, abs=1e-3)
    # row indices are disjoint (train_test_split preserves the original index)
    assert set(X_train.index).isdisjoint(set(X_test.index))
    assert len(set(X_train.index) | set(X_test.index)) == 45211


def test_split_is_deterministic(split):
    again = data_loader.get_split()
    pd.testing.assert_frame_equal(split[0], again[0])
    pd.testing.assert_series_equal(split[2], again[2])


def test_quality_report_before_and_after():
    report = data_loader.quality_report()
    assert "cleaned (Member 01)" in report.index
    cleaned = report.loc["cleaned (Member 01)"]
    assert cleaned["rows"] == 45211
    assert cleaned["missing_cells"] == 0
    assert cleaned["duplicate_rows"] == 0
    assert cleaned["negative_pdays"] == 0
    if "raw (UCI)" in report.index:
        raw = report.loc["raw (UCI)"]
        assert raw["rows"] == 45211
        assert raw["negative_pdays"] > 0  # raw uses -1 for "never contacted"


def test_leakage_audit_flags_post_call_columns():
    audit = data_loader.leakage_audit().set_index("column")
    assert audit.loc["duration", "role"] == "excluded"
    assert audit.loc["campaign", "role"] == "excluded"
    assert audit.loc["previously_contacted", "role"] == "excluded"
    assert audit.loc[cfg.TARGET, "role"] == "target"
    assert audit.loc["age", "role"] == "feature"
    assert audit.loc["poutcome", "role"] == "feature"


def test_describe_and_unique_values():
    stats = data_loader.describe()
    assert "age" in stats.index and "job" in stats.index
    levels = data_loader.unique_values()
    assert set(levels["marital"]) == {"divorced", "married", "single"}
    assert isinstance(levels["balance"], str)


def test_at_least_three_evidence_backed_insights():
    findings = data_loader.insights()
    assert len(findings) >= 3
    for insight in findings:
        assert insight["finding"]
        assert insight["evidence"]
        assert insight["implication"]
    # insight 2 must be backed by real numbers, not placeholders
    assert "%" in findings[1]["finding"]
