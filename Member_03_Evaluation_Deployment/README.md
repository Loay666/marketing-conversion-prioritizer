# Member 03 — Evaluation, Reliability, XAI & Deployment

This folder consumes **only** the outputs of Member 01 (cleaned dataset) and Member 02
(saved best model, exact train/test split, schema). It does not train or select a model.

## Files

| File | Purpose |
|---|---|
| `evaluation.py` | Final one-off test evaluation, metrics, plots, threshold analysis, train-only reliability assessment |
| `error_analysis.py` | FP/FN examples, correct vs incorrect counts, error rates by client group |
| `explainability.py` | Global SHAP importance, local SHAP waterfall plots, interpretation report |
| `reports/` | JSON/CSV/text reports plus `shap_artifacts.joblib` for the app |
| `visualizations/` | PNG plots consumed by the Streamlit app and final notebook |

## How to run

From the project root, after Member 02's training has completed:

```bash
python Member_03_Evaluation_XAI_Deployment/evaluation.py
python Member_03_Evaluation_XAI_Deployment/error_analysis.py
python Member_03_Evaluation_XAI_Deployment/explainability.py
```

## Evaluation methodology

- **Exact split:** `m02_pipeline.split_data()` (stratified, 20% test, `random_state=42`) —
  the same function and seed used by Member 02. No new split is created.
- **No test leakage:** the model was selected by Member 02 from train-only 5-fold CV.
  Member 03 never tunes or re-fits it; the test split is evaluated once for reporting.
- **Metrics:** accuracy, precision, recall, F1, ROC-AUC, PR-AUC, specificity, confusion matrix,
  classification report, ROC and precision–recall curves, threshold sweep.
- **Reliability:** the tuned model uses `class_weight='balanced'`, so `predict_proba` outputs
  are **prediction scores, not calibrated probabilities**. Calibration is assessed with
  out-of-fold predictions on the **training split only** (Brier score, reliability diagram),
  followed by score-distribution and confidence-band analysis on the test set.

## Error analysis

`error_analysis.py` reads the saved test predictions (it does not re-select anything), reports
false positives (over-contacted clients) and false negatives (missed subscribers), exports
example records, and tabulates metrics by previous campaign outcome, job, contact channel and
age group. Findings are descriptive, not causal.

## Explainability

SHAP is applied to the encoded matrix produced by the pipeline's own preprocessing steps:

- **Global:** mean |SHAP| importance table, bar chart and beeswarm summary plot.
- **Local:** waterfall plots for a high-score true subscriber and a high-score non-subscriber,
  with per-feature contribution CSVs.
- **Fallback:** if a tree/linear explainer is unavailable, a model-agnostic SHAP Permutation
  explainer is used automatically.

`reports/shap_artifacts.joblib` stores a small background sample, feature names and base value
so the Streamlit app can compute a local explanation for a newly scored client without re-reading
the full training set.

## Streamlit integration

The app (`app/app.py` locally; root `app.py` in the GitHub repository) loads:

- `../Member_02_Model_Development/models/best_model.joblib` and `input_schema.json`
- this folder's `reports/test_metrics.json`, `reports/shap_artifacts.joblib` and PNG artifacts

Launch it from the project root:

```bash
streamlit run app/app.py
```
