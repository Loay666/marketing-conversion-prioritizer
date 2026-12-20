"""Streamlit application tests using Streamlit's official AppTest harness.

These tests execute ``app.py`` end to end: startup, every navigation section, the
prediction form submission and graceful handling of missing artifacts.
"""
from __future__ import annotations

import pytest

from src import cfg

streamlit_testing = pytest.importorskip("streamlit.testing.v1")
AppTest = streamlit_testing.AppTest

APP_FILE = str(cfg.ROOT / "app.py")
SECTIONS = ["Overview", "Client Input & Prediction", "Explainability",
            "Model Performance", "Data & Insights"]


def _app() -> "AppTest":
    app = AppTest.from_file(APP_FILE, default_timeout=180)
    app.run()
    return app


def _button(app, label: str):
    for button in app.button:
        if button.label == label:
            return button
    raise AssertionError(f"button {label!r} not found; have {[b.label for b in app.button]}")


def test_app_starts_without_exception():
    app = _app()
    assert not app.exception, app.exception
    assert app.title[0].value == cfg.APP_TITLE


def test_overview_shows_model_and_metrics():
    app = _app()
    labels = [metric.label for metric in app.metric]
    assert "ROC-AUC" in labels
    assert "Accuracy" in labels
    assert "F1" in labels


@pytest.mark.parametrize("section", SECTIONS)
def test_every_section_renders(section):
    app = _app()
    app.sidebar.radio[0].set_value(section).run()
    assert not app.exception, f"{section}: {app.exception}"


def test_prediction_form_scores_a_client():
    app = _app()
    app.sidebar.radio[0].set_value("Client Input & Prediction").run()
    assert not app.exception
    _button(app, "Score client").click().run()
    assert not app.exception, app.exception
    labels = [metric.label for metric in app.metric]
    assert "Predicted class" in labels
    assert "Ranking score" in labels
    assert "Contact priority" in labels
    prediction = next(m for m in app.metric if m.label == "Predicted class").value
    assert prediction in {"YES", "NO"}
    # local SHAP explanation is rendered under the result
    assert any("Why this score?" in m.value for m in app.markdown)


def test_threshold_slider_changes_the_prediction():
    app = _app()
    app.sidebar.radio[0].set_value("Client Input & Prediction").run()
    app.slider[0].set_value(0.95).run()
    _button(app, "Score client").click().run()
    assert not app.exception
    prediction = next(m for m in app.metric if m.label == "Predicted class").value
    assert prediction == "NO"


def test_explainability_without_scoring_is_graceful():
    app = _app()
    app.sidebar.radio[0].set_value("Explainability").run()
    assert not app.exception
    assert any("Score a client" in info.value for info in app.info)


def test_explainability_after_scoring_shows_local_explanation():
    app = _app()
    app.sidebar.radio[0].set_value("Client Input & Prediction").run()
    _button(app, "Score client").click().run()
    app.sidebar.radio[0].set_value("Explainability").run()
    assert not app.exception
    assert any("Why this score?" in m.value for m in app.markdown)


def test_performance_section_shows_comparison_and_error_analysis():
    app = _app()
    app.sidebar.radio[0].set_value("Model Performance").run()
    assert not app.exception
    subheaders = [header.value for header in app.subheader]
    assert "Operating point: threshold trade-off" in subheaders
    assert "Model comparison (train cross-validation)" in subheaders
    assert "Error analysis" in subheaders
    assert "Reliability" in subheaders


def test_missing_model_is_handled_without_crashing(monkeypatch):
    monkeypatch.setattr(cfg, "MODEL_PATH", cfg.MODELS_DIR / "does_not_exist.joblib")
    app = _app()
    app.sidebar.radio[0].set_value("Client Input & Prediction").run()
    assert not app.exception, app.exception
    assert any("missing" in error.value.lower() for error in app.error)


def test_missing_metrics_is_handled_without_crashing(monkeypatch, tmp_path):
    monkeypatch.setattr(cfg, "REPORTS_DIR", tmp_path)
    app = _app()
    app.sidebar.radio[0].set_value("Model Performance").run()
    assert not app.exception, app.exception
    assert any("No saved metrics" in warning.value for warning in app.warning)
