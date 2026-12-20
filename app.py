"""Bank Marketing Conversion Prediction & Prioritization - Streamlit application.

Run from the project root:  streamlit run app/app.py
No model is trained here: the app loads the pipeline saved by Member 02 and the
evaluation/XAI artifacts saved by Member 03.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

HERE = Path(__file__).resolve().parent
# Works both from app/app.py (local layout) and from a root-level app.py (GitHub layout).
ROOT = HERE if (HERE / "Member_02_Model_Development").exists() else HERE.parent
M2_DIR = ROOT / "Member_02_Model_Development"
M3_DIR = ROOT / "Member_03_Evaluation_XAI_Deployment"
if not M3_DIR.exists():
    M3_DIR = ROOT / "Member_03_Evaluation_Deployment"
for p in (str(M2_DIR), str(M3_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import predict  # noqa: E402  (Member 02 prediction API)

st.set_page_config(page_title="Bank Marketing Prioritizer", page_icon="🏦", layout="wide")

M2_MODELS = M2_DIR / "models"
M3_REPORTS = M3_DIR / "reports"
M3_VIZ = M3_DIR / "visualizations"


def load_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        st.warning(f"Could not load {path.name}: {exc}")
        return None


def show_image(path: Path, caption: str = ""):
    if path.exists():
        st.image(str(path), caption=caption, width="stretch")
    else:
        st.info(f"Visualization not available yet: {path.relative_to(ROOT)}")


@st.cache_resource(show_spinner=False)
def get_model():
    return predict.load_model()


@st.cache_data(show_spinner=False)
def get_schema():
    return predict.load_schema()


def build_input_form(schema: dict) -> dict:
    """Widgets are generated directly from the saved input schema."""
    record = {}
    with st.form("client_form"):
        cols = st.columns(3)
        for i, (name, spec) in enumerate(schema["features"].items()):
            with cols[i % 3]:
                if spec["type"] == "numeric":
                    record[name] = st.number_input(
                        f"{name.replace('_', ' ').title()} ({name})",
                        min_value=float(spec["min"]), max_value=float(spec["max"]),
                        value=float(spec["median"]), step=1.0,
                        help=f"Training range: {spec['min']:.0f} to {spec['max']:.0f}")
                else:
                    record[name] = st.selectbox(
                        f"{name.replace('_', ' ').title()} ({name})",
                        options=spec["allowed"], index=0)
        submitted = st.form_submit_button("Score client")
    return record if submitted else {}


def priority_band(score: float) -> str:
    """Relative score bands, not calibrated probability thresholds."""
    if score >= 0.5:
        return "High"
    if score >= 0.25:
        return "Medium"
    return "Low"


def render_overview():
    st.title("Bank Marketing Conversion Prediction & Prioritizer")
    st.write(
        "Predict which clients are most likely to subscribe to a term deposit so the bank can "
        "prioritise its marketing contacts. The model was trained by Member 02 on Member 01's "
        "cleaned dataset; Member 03 evaluated and explained it.")
    st.markdown("**Objective:** rank clients by subscription likelihood using only information "
                "available *before* the marketing call (`duration` and `campaign` are excluded).")

    info = load_json(M2_MODELS / "model_info.json")
    metrics = load_json(M3_REPORTS / "test_metrics.json")
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Model information")
        if info:
            st.write(f"- Selected model: **{info.get('best_model')}**")
            st.write(f"- Tuning: RandomizedSearchCV, ROC-AUC, on training split only")
            st.write(f"- Random state: {info.get('random_state')}; test size: {info.get('test_size')}")
            st.write(f"- Best parameters: `{info.get('best_params')}`")
        else:
            st.warning("Model info is missing. Run Member 02's training script first.")
        st.caption(info.get("probability_note", "") if info else "")
    with col2:
        st.subheader("Final test metrics")
        if metrics:
            c1, c2, c3 = st.columns(3)
            c1.metric("ROC-AUC", f"{metrics['roc_auc']:.3f}")
            c2.metric("PR-AUC", f"{metrics['pr_auc']:.3f}")
            c3.metric("Accuracy", f"{metrics['accuracy']:.3f}")
            c1.metric("Precision", f"{metrics['precision']:.3f}")
            c2.metric("Recall", f"{metrics['recall']:.3f}")
            c3.metric("F1", f"{metrics['f1']:.3f}")
        else:
            st.warning("Evaluation report not found. Run Member 03's evaluation.py first.")
    st.info("Scores are ranking scores: the tuned model uses class weighting, so they are "
            "not calibrated probabilities.")


def render_prediction():
    st.header("Client input & prediction")
    try:
        schema = get_schema()
        get_model()
    except Exception as exc:  # noqa: BLE001
        st.error(f"Model or schema could not be loaded: {exc}")
        st.stop()
    record = build_input_form(schema)
    if record:
        try:
            result = predict.predict_client(record)
            st.session_state["last_record"] = record
            st.session_state["last_result"] = result
            score = result["score"]
            st.subheader("Prediction result")
            c1, c2, c3 = st.columns(3)
            c1.metric("Predicted class", result["prediction"].upper())
            c2.metric("Prediction score", f"{score:.3f}")
            c3.metric("Contact priority", priority_band(score))
            st.progress(min(1.0, max(0.0, score)))
            st.write(f"Decision threshold: {result['threshold']:.2f}")
            st.caption(result["note"])
            for warning in result["warnings"]:
                st.warning(warning)
        except ValueError as exc:
            st.error(f"Invalid input: {exc}")
        except Exception as exc:  # noqa: BLE001
            st.error(f"Prediction failed: {exc}")

    st.markdown("---")
    st.subheader("Batch scoring (CSV)")
    upload = st.file_uploader("Upload a CSV with the same client columns", type=["csv"])
    if upload is not None:
        try:
            batch = pd.read_csv(upload)
            out = predict.predict_batch(batch, strict=False)
            st.dataframe(out.head(50), width="stretch")
            st.download_button("Download scored CSV", out.to_csv(index=False).encode("utf-8"),
                               file_name="scored_clients.csv")
        except Exception as exc:  # noqa: BLE001
            st.error(f"Batch prediction failed: {exc}")


def render_explainability():
    st.header("Explainability")
    show_image(M3_VIZ / "global_feature_importance.png", "Global feature importance (mean |SHAP|)")
    show_image(M3_VIZ / "shap_summary_beeswarm.png", "SHAP summary plot")

    record = st.session_state.get("last_record")
    if record is None:
        st.info("Score a client in the *Client input & prediction* tab to see a local explanation.")
        return
    artifact_path = M3_REPORTS / "shap_artifacts.joblib"
    if not artifact_path.exists():
        st.warning("SHAP artifacts missing. Run Member 03's explainability.py first.")
        return
    try:
        import joblib
        from explainability import local_explanation
        model = get_model()
        artifact = joblib.load(artifact_path)
        contrib, _, _, _ = local_explanation(model, pd.DataFrame([record]), artifact)
        st.subheader("Local explanation for this client")
        st.write("Features that push the prediction score up (positive) or down (negative):")
        st.dataframe(contrib, width="stretch")
        fig_df = contrib.iloc[::-1]
        st.bar_chart(fig_df.set_index("feature")["shap_value"])
        # Also show the saved waterfall for a representative client.
        show_image(M3_VIZ / "shap_waterfall_true_positive.png", "Example: SHAP waterfall")
    except Exception as exc:  # noqa: BLE001
        st.warning(f"Local explanation unavailable: {exc}")


def render_performance():
    st.header("Model performance (final untouched test set)")
    metrics = load_json(M3_REPORTS / "test_metrics.json")
    if metrics is None:
        st.warning("No saved metrics found. Run Member 03's evaluation.py first.")
        return
    for i, key in enumerate(["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "specificity"]):
        if i % 4 == 0:
            cols = st.columns(4)
        cols[i % 4].metric(key.upper(), f"{metrics[key]:.3f}")
    left, right = st.columns(2)
    with left:
        show_image(M3_VIZ / "confusion_matrix.png", "Confusion matrix")
        show_image(M3_VIZ / "roc_curve.png", "ROC curve")
    with right:
        show_image(M3_VIZ / "precision_recall_curve.png", "Precision-Recall curve")
        show_image(M3_VIZ / "score_distribution.png", "Prediction score distribution")
    report = M3_REPORTS / "classification_report.txt"
    if report.exists():
        with st.expander("Classification report"):
            st.text(report.read_text(encoding="utf-8"))
    else:
        st.info("Classification report not available.")
    show_image(M3_VIZ / "reliability_calibration.png",
               "Reliability (train out-of-fold only; scores are not calibrated probabilities)")


def main():
    st.sidebar.title("Navigation")
    tab = st.sidebar.radio("Section", ["Overview", "Client Input & Prediction",
                                      "Explainability", "Model Performance"])
    st.sidebar.caption("Streamlit app - no training is performed here.")
    if tab == "Overview":
        render_overview()
    elif tab == "Client Input & Prediction":
        render_prediction()
    elif tab == "Explainability":
        render_explainability()
    else:
        render_performance()


if __name__ == "__main__":
    main()
