# Explainability report (Member 03)

Method: SHAP on the encoded matrix produced by the saved M2 pipeline
(`explainer_kind=tree`). The values below are
model attributions for a *prediction score*, not causal effects.

## Global importance (top features)
- `contact_unknown` (mean |SHAP| 0.264): contact channel not recorded.
- `previous_success` (mean |SHAP| 0.214): previous campaign outcome was success.
- `has_any_loan` (mean |SHAP| 0.180): has a housing or personal loan.
- `contact_cellular` (mean |SHAP| 0.168): reached by mobile phone (usually a better channel).
- `balance` (mean |SHAP| 0.143): account balance (log-transformed).
- `month_may` (mean |SHAP| 0.120): encoded client/campaign attribute.
- `day` (mean |SHAP| 0.119): day of the month contacted.
- `age` (mean |SHAP| 0.111): client age.

## Local explanations
`shap_waterfall_true_positive.png` and `shap_waterfall_false_positive.png` show how individual
encoded features push a single client's score up or down, starting from the model's base value.
Per-client contribution tables are saved as `local_explanation_*.csv`.

## Interpretation and limitations
- Domain sense: prior campaign success and contact channel are known drivers of term-deposit
  subscription in the UCI bank marketing data; the model's rankings are consistent with that.
- The `unknown` values are recorded categories in M1's cleaned file, not imputed missing values.
- One-hot columns represent a single category of a categorical feature; a negative SHAP value
  means that category lowers the score relative to the base value.
- Feature importance is **associational**: it does not prove that changing a feature would change
  a client's behaviour. Seasonality (`month`) and channel effects can reflect campaign strategy.
- Because the selected model uses `class_weight='balanced'`, SHAP explains a re-weighted score.
  It should be used to prioritise contacts, not to quote a calibrated subscription probability.
- For HistGradientBoosting, SHAP's strict additivity check is disabled (`check_additivity=False`):
  attributions are still useful for ranking features, but exact additive reconstruction of the
  model output is not guaranteed.
