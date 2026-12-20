"""Bank Marketing Conversion Prioritizer — Streamlit application.

Run from the repository root::

    streamlit run app.py

The app never trains anything. It loads the pipeline saved by ``src/train.py`` and
the evaluation / XAI artifacts in ``outputs/``. Every panel degrades gracefully
when an artifact is missing.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src import cfg, data_loader, feature_engineering
from src import explainability as xai
from src import predict as predict_api

st.set_page_config(page_title=cfg.APP_TITLE, page_icon=cfg.APP_ICON, layout="wide")

# --------------------------------------------------------------------------- helpers
@st.cache_resource(show_spinner=False)
def get_model():
    return predict_api.load_model()


@st.cache_data(show_spinner=False)
def get_schema() -> dict:
    return predict_api.load_schema()


@st.cache_data(show_spinner=False)
def get_json(path: str):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        st.warning(f"Could not read {Path(path).name}: {exc}")
        return None


@st.cache_data(show_spinner=False)
def get_csv(path: str):
    try:
        return pd.read_csv(path)
    except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError):
        return None


@st.cache_data(show_spinner=False)
def get_quality() -> pd.DataFrame | None:
    try:
        return data_loader.quality_report()
    except FileNotFoundError:
        return None


@st.cache_data(show_spinner=False)
def get_insights() -> list[dict] | None:
    try:
        return data_loader.insights()
    except FileNotFoundError:
        return None


@st.cache_data(show_spinner=False)
def get_importance() -> pd.DataFrame | None:
    path = cfg.REPORTS_DIR / "global_feature_importance.csv"
    return get_csv(str(path)) if path.exists() else None


def show_image(path: Path, caption: str = "") -> None:
    if path.exists():
        st.image(str(path), caption=caption, width="stretch")
    else:
        st.info(f"Visualization not available: {path.name}. "
                "Run `python -m src.evaluate` and `python -m src.explainability`.")


def artifacts_ready() -> bool:
    """True when the minimum set of artifacts for prediction exists."""
    return all(p.is_file() for p in (cfg.MODEL_PATH, cfg.SCHEMA_PATH))


# ------------------------------------------------------------------------- dashboard
def render_overview() -> None:
    st.title(cfg.APP_TITLE)
    st.write(
        "Rank bank-marketing clients by how likely they are to subscribe to a term deposit, "
        "so the campaign team can contact the most promising clients first. Only information "
        "known **before** the call is used — `duration` and `campaign` are excluded."
    )

    info = get_json(str(cfg.MODEL_INFO_PATH))
    metrics = get_json(str(cfg.REPORTS_DIR / "test_metrics.json"))
    operating = get_json(str(cfg.OPERATING_POINT_PATH))

    left, right = st.columns([1, 1])
    with left:
        st.subheader("Model")
        if info:
            st.markdown(f"- **Algorithm:** `{info['best_model']}` "
                        f"(`class_weight='balanced'`)")
            st.markdown(f"- **Selection:** {info['selection_metric']}")
            st.markdown(f"- **CV folds:** {info['cv_folds']} · "
                        f"**seed:** {info['random_state']} · "
                        f"**test size:** {info['test_size']}")
            st.markdown(f"- **Training rows:** {info['train_rows']:,}")
            st.caption(info.get("probability_note", ""))
        else:
            st.warning("Model metadata missing. Run `python -m src.train`.")
    with right:
        st.subheader("Final test metrics (untouched split)")
        if metrics:
            row1 = st.columns(3)
            row1[0].metric("ROC-AUC", f"{metrics['roc_auc']:.3f}")
            row1[1].metric("PR-AUC", f"{metrics['pr_auc']:.3f}")
            row1[2].metric("Accuracy", f"{metrics['accuracy']:.3f}")
            row2 = st.columns(3)
            row2[0].metric("Precision", f"{metrics['precision']:.3f}")
            row2[1].metric("Recall", f"{metrics['recall']:.3f}")
            row2[2].metric("F1", f"{metrics['f1']:.3f}")
            st.caption(f"Decision threshold {metrics['threshold']:.2f} · "
                       f"{metrics['positive_rate']:.1%} of test clients actually subscribed.")
        else:
            st.warning("Evaluation report missing. Run `python -m src.evaluate`.")

    if operating:
        st.info(
            "**Scores are ranking scores, not calibrated probabilities** — the model uses "
            "class weighting. A train-only out-of-fold study selects "
            f"`{operating['threshold']:.2f}` as the F1-optimal threshold "
            f"(OOF F1 {operating['oof_f1']:.3f}). The default here stays at "
            f"`{operating['baseline_threshold']:.2f}` to preserve recall; change it in the "
            "*Client Input & Prediction* tab."
        )

    st.markdown("---")
    cols = st.columns(4)
    cols[0].markdown("**Dataset**\n\nUCI Bank Marketing\n\n45,211 clients · 17 columns")
    cols[1].markdown("**Target**\n\nTerm-deposit subscription\n\n11.70% positive")
    cols[2].markdown("**Task**\n\nBinary classification\n+ contact prioritisation")
    cols[3].markdown("**Explainability**\n\nSHAP global importance\n+ per-client attributions")


# ------------------------------------------------------------------------- prediction
def render_prediction() -> None:
    st.header("Client input & prediction")
    if not artifacts_ready():
        st.error("Model artifacts are missing. Run `python -m src.train` first.")
        return
    try:
        schema = get_schema()
        get_model()
    except Exception as exc:  # noqa: BLE001
        st.error(f"Model or schema could not be loaded: {exc}")
        return

    operating = get_json(str(cfg.OPERATING_POINT_PATH)) or {}
    default_threshold = float(operating.get("baseline_threshold", cfg.DECISION_THRESHOLD))
    oof_threshold = float(operating.get("threshold", default_threshold))

    threshold = st.slider(
        "Decision threshold", min_value=0.05, max_value=0.95,
        value=default_threshold, step=0.01,
        help=("A client is labelled 'yes' when the score is at or above this value. "
              f"The train-OOF F1-optimal threshold is {oof_threshold:.2f}."),
    )
    if operating:
        st.caption(
            f"Train-OOF selected threshold: **{oof_threshold:.2f}** — on the test set that "
            f"gives accuracy {operating['at_selected_threshold']['accuracy']:.3f}, "
            f"F1 {operating['at_selected_threshold']['f1']:.3f}, "
            f"recall {operating['at_selected_threshold']['recall']:.3f}. "
            "Lower the threshold to catch more subscribers, raise it to waste fewer calls."
        )

    with st.form("client_form"):
        st.markdown("#### Client details")
        columns = st.columns(3)
        record = {}
        for i, (name, spec) in enumerate(schema["features"].items()):
            label = name.replace("_", " ").title()
            with columns[i % 3]:
                if spec["type"] == "numeric":
                    record[name] = st.number_input(
                        f"{label} ({name})",
                        min_value=float(spec["min"]), max_value=float(spec["max"]),
                        value=float(spec["median"]),
                        step=1.0 if name != "balance" else 100.0,
                        help=f"Training range: {spec['min']:.0f} – {spec['max']:.0f}")
                else:
                    record[name] = st.selectbox(f"{label} ({name})", options=spec["allowed"],
                                                index=0)
        submitted = st.form_submit_button("Score client", type="primary")

    if submitted:
        try:
            result = predict_api.predict_client(record, threshold=threshold)
            st.session_state["last_record"] = record
            st.session_state["last_result"] = result
        except ValueError as exc:
            st.error(f"Invalid input: {exc}")
        except Exception as exc:  # noqa: BLE001
            st.error(f"Prediction failed: {exc}")

    result = st.session_state.get("last_result")
    if result:
        score = float(result["score"])
        st.subheader("Prediction result")
        c1, c2, c3 = st.columns(3)
        c1.metric("Predicted class", result["prediction"].upper())
        c2.metric("Ranking score", f"{score:.3f}")
        c3.metric("Contact priority", predict_api.priority_band(score))
        st.progress(min(1.0, max(0.0, score)))
        st.caption(
            f"Threshold {threshold:.2f} · the score is a **relative ranking score**, not a "
            "calibrated probability of subscription."
        )
        for warning in result.get("warnings", []):
            st.warning(warning)

        render_local_explanation(st.session_state.get("last_record"), score)

    st.markdown("---")
    st.subheader("Batch scoring (CSV)")
    st.caption("Upload a CSV with the client columns. `duration`, `campaign` and "
               "`previously_contacted` are ignored if present.")
    upload = st.file_uploader("Upload client CSV", type=["csv"])
    if upload is not None:
        try:
            batch = pd.read_csv(upload)
            errors, warnings = predict_api.validate_input(batch, strict=False)
            if errors:
                st.error("Invalid file: " + " | ".join(errors))
            else:
                for warning in warnings[:5]:
                    st.warning(warning)
                scored = predict_api.score_frame(batch, threshold=threshold)
                st.success(f"Scored {len(scored):,} clients.")
                st.dataframe(scored.head(100), width="stretch")
                st.download_button("Download scored CSV",
                                   scored.to_csv(index=False).encode("utf-8"),
                                   file_name="scored_clients.csv")
        except pd.errors.EmptyDataError:
            st.error("The uploaded file is empty.")
        except Exception as exc:  # noqa: BLE001
            st.error(f"Batch prediction failed: {exc}")


def render_local_explanation(record: dict | None, score: float) -> None:
    """SHAP contributions for the client that was just scored."""
    if record is None:
        return
    artifact_file = cfg.REPORTS_DIR / "shap_artifacts.joblib"
    if not artifact_file.exists():
        st.info("Local explanation unavailable: run `python -m src.explainability`.")
        return
    try:
        contributions = xai.local_explanation(get_model(), pd.DataFrame([record]),
                                              top_n=10)
        st.markdown("#### Why this score?")
        st.caption("Top SHAP contributions for this client (positive = pushes the score up).")
        st.dataframe(contributions, width="stretch")
        chart = contributions.iloc[::-1].set_index("feature")["shap_value"]
        st.bar_chart(chart)
        for sentence in xai.explain_in_words(contributions, top_n=3):
            st.markdown(f"- {sentence}")
    except Exception as exc:  # noqa: BLE001
        st.warning(f"Local explanation unavailable: {exc}")


# ----------------------------------------------------------------------- explainability
def render_explainability() -> None:
    st.header("Explainability")
    st.caption("SHAP values on the encoded matrix produced by the saved pipeline. "
               "Attributions are associational, not causal.")

    importance = get_importance()
    left, right = st.columns(2)
    with left:
        show_image(cfg.FIGURES_DIR / "global_feature_importance.png",
                   "Global feature importance (mean |SHAP|)")
    with right:
        show_image(cfg.FIGURES_DIR / "shap_summary_beeswarm.png",
                   "SHAP summary — direction and magnitude per encoded feature")

    if importance is not None:
        with st.expander("Global importance table", expanded=False):
            st.dataframe(importance.head(25), width="stretch")

    st.markdown("---")
    st.subheader("Local explanation")
    if st.session_state.get("last_record") is None:
        st.info("Score a client in **Client Input & Prediction** to see their explanation here.")
    else:
        result = st.session_state.get("last_result", {})
        render_local_explanation(st.session_state["last_record"],
                                 float(result.get("score", 0.0)))

    st.markdown("---")
    st.subheader("Saved example explanations")
    col1, col2 = st.columns(2)
    with col1:
        show_image(cfg.FIGURES_DIR / "shap_waterfall_true_positive.png",
                   "Client who actually subscribed")
    with col2:
        show_image(cfg.FIGURES_DIR / "shap_waterfall_false_positive.png",
                   "High-score client who did not subscribe")

    report = cfg.REPORTS_DIR / "explainability_report.md"
    if report.exists():
        with st.expander("Full explainability report"):
            st.markdown(report.read_text(encoding="utf-8"))


# ------------------------------------------------------------------------- evaluation
def render_performance() -> None:
    st.header("Model performance")
    metrics = get_json(str(cfg.REPORTS_DIR / "test_metrics.json"))
    if metrics is None:
        st.warning("No saved metrics found. Run `python -m src.evaluate` first.")
        return

    st.caption("Final evaluation on the untouched test split (9,043 clients, seed 42).")
    keys = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "specificity"]
    for index, key in enumerate(keys):
        if index % 4 == 0:
            columns = st.columns(4)
        columns[index % 4].metric(key.upper().replace("_", "-"), f"{metrics[key]:.3f}")
    st.caption(f"Threshold {metrics['threshold']:.2f} · TP {metrics['true_positive']} · "
               f"FP {metrics['false_positive']} · TN {metrics['true_negative']} · "
               f"FN {metrics['false_negative']}")

    # --- operating point -------------------------------------------------------
    operating = get_json(str(cfg.REPORTS_DIR / "operating_point_test.json"))
    if operating:
        st.markdown("---")
        st.subheader("Operating point: threshold trade-off")
        table = pd.DataFrame({
            f"baseline @{operating['baseline_threshold']['threshold']:.2f}":
                operating["baseline_threshold"],
            f"train-OOF @{operating['oof_selected_threshold']['threshold']:.2f}":
                operating["oof_selected_threshold"],
        }).loc[["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "specificity"]]
        st.dataframe(table.round(4), width="stretch")
        st.caption(operating["note"])

    # --- model comparison ------------------------------------------------------
    comparison = get_csv(str(cfg.REPORTS_DIR / "model_comparison_final.csv"))
    if comparison is not None:
        st.markdown("---")
        st.subheader("Model comparison (train cross-validation)")
        st.dataframe(comparison.round(4), width="stretch")
        st.caption("Identical folds for every candidate; the test split was never used here.")

    # --- curves ---------------------------------------------------------------
    st.markdown("---")
    left, right = st.columns(2)
    with left:
        show_image(cfg.FIGURES_DIR / "confusion_matrix.png", "Confusion matrix — test set")
        show_image(cfg.FIGURES_DIR / "roc_curve.png", "ROC curve — test set")
    with right:
        show_image(cfg.FIGURES_DIR / "precision_recall_curve.png", "Precision–recall curve")
        show_image(cfg.FIGURES_DIR / "score_distribution.png", "Score distribution — test set")

    report = cfg.REPORTS_DIR / "classification_report.txt"
    if report.exists():
        with st.expander("Classification report"):
            st.text(report.read_text(encoding="utf-8"))

    # --- error analysis --------------------------------------------------------
    st.markdown("---")
    st.subheader("Error analysis")
    counts = get_csv(str(cfg.REPORTS_DIR / "error_counts.csv"))
    if counts is not None:
        st.dataframe(counts, width="stretch")
    groups = get_csv(str(cfg.REPORTS_DIR / "error_analysis_by_group.csv"))
    if groups is not None:
        show_image(cfg.FIGURES_DIR / "errors_by_group.png",
                   "False positives and false negatives by previous campaign outcome")
        with st.expander("Metrics by group"):
            st.dataframe(groups, width="stretch")
    left, right = st.columns(2)
    with left:
        examples = get_csv(str(cfg.REPORTS_DIR / "false_negatives_examples.csv"))
        if examples is not None:
            with st.expander("False negatives — missed subscribers"):
                st.dataframe(examples.head(15), width="stretch")
    with right:
        examples = get_csv(str(cfg.REPORTS_DIR / "false_positives_examples.csv"))
        if examples is not None:
            with st.expander("False positives — over-contacted clients"):
                st.dataframe(examples.head(15), width="stretch")

    # --- reliability -----------------------------------------------------------
    st.markdown("---")
    st.subheader("Reliability")
    show_image(cfg.FIGURES_DIR / "reliability_calibration.png",
               "Reliability diagram — train out-of-fold only")
    st.info("The tuned model uses class weighting, so scores are **not calibrated "
            "probabilities**. The reliability plot is computed on training out-of-fold "
            "predictions only; no test information is used for calibration assessment.")


# --------------------------------------------------------------------- data & insights
def render_data() -> None:
    st.header("Data & insights")
    st.caption("Member 01's cleaned dataset is the single modelling input.")

    quality = get_quality()
    if quality is not None:
        st.subheader("Before / after cleaning")
        st.dataframe(quality, width="stretch")
    else:
        st.warning("Dataset not found. Place `bank_marketing_cleaned.xlsx` in "
                   "`Member_01_Data_EDA/` or `bank-full.csv` in `data/`.")

    try:
        st.subheader("Leakage audit")
        st.dataframe(data_loader.leakage_audit(), width="stretch", height=320)
    except FileNotFoundError:
        pass

    insights = get_insights()
    if insights:
        st.subheader("Data-driven insights")
        for insight in insights[:3]:
            with st.container(border=True):
                st.markdown(f"**{insight['id']}. {insight['title']}**")
                st.write(insight["finding"])
                st.caption(f"Evidence: {insight['evidence']}  ·  {insight['implication']}")

    st.subheader("Feature engineering")
    st.dataframe(feature_engineering.catalogue(), width="stretch")

    st.subheader("Preprocessing pipeline")
    from src.preprocessing import describe_steps
    st.dataframe(describe_steps(), width="stretch")


# ------------------------------------------------------------------------------ main
def main() -> None:
    st.sidebar.title("Navigation")
    section = st.sidebar.radio(
        "Section",
        ["Overview", "Client Input & Prediction", "Explainability",
         "Model Performance", "Data & Insights"],
    )
    st.sidebar.caption("No training happens in this app — artifacts are loaded from disk.")

    pages = {
        "Overview": render_overview,
        "Client Input & Prediction": render_prediction,
        "Explainability": render_explainability,
        "Model Performance": render_performance,
        "Data & Insights": render_data,
    }
    pages[section]()


if __name__ == "__main__":
    main()
