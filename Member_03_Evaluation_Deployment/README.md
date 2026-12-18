# Member 03 — Evaluation and deployment

## Role

Judge the model Member 02 selects, explain it, and prepare the results screen. Own evaluation, error analysis, reliability analysis, explainable AI (SHAP), the Streamlit results interface, and deployment preparation.

## Files

| Path | Purpose |
| --- | --- |
| `notebooks/01_model_evaluation.ipynb` | Metric plan |
| `notebooks/02_error_analysis.ipynb` | Error-slice plan |
| `notebooks/03_reliability_analysis.ipynb` | Probability quality plan |
| `notebooks/04_explainable_ai.ipynb` | SHAP plan |
| `src/evaluation.py` | Later metrics |
| `src/error_analysis.py` | Later error slices |
| `src/explainability.py` | Later SHAP summary |
| `src/deployment_utils.py` | Later local run notes in code form |
| `streamlit_results.py` | Later results screen |
| `outputs/figures/` | Empty until charts exist |
| `outputs/reports/` | Empty until evaluation write-ups exist |

## Fixed constraints

- Do not rank candidates by refitting on the final test set.
- Explain only the selected pre-contact model, which must not depend on `duration`.
- The results screen displays saved scores. It does not train.
- Deployment preparation means a documented local handoff, not a live server in this template.

## Template limit

No metrics, no SHAP values, no screenshots, and no deployment have been produced.
