# Member 02 — Model Development

Binary classification of term-deposit subscription (`y`: yes → 1, no → 0). This folder owns
data preparation, feature engineering, model comparison, tuning, selection and the saved
prediction pipeline. **The test split is never used here** — Member 03 owns it.

## Files

| File | Purpose |
|---|---|
| `M2.ipynb` | Original member notebook (preserved; the embedded modules below are corrected copies of its code) |
| `m02_pipeline.py` | Data loading, the ONE official split, feature engineering, preprocessing, input schema |
| `train_models.py` | Genuine baselines, FE/imbalance comparisons, RandomizedSearchCV, selection, saving |
| `predict.py` | Model loading, input validation, single-client and batch prediction |
| `models/` | `best_model.joblib`, three tuned pipelines, `input_schema.json`, `model_info.json` |
| `reports/` | Comparison CSVs, tuning results and feature log |

## How to run

From the project root:

```bash
# quick smoke test (3 folds, 4 tuning iterations)
python Member_02_Model_Development/train_models.py --fast

# final configuration used for the delivered artifacts (5 folds, 10 iterations)
python Member_02_Model_Development/train_models.py --cv 5 --n-iter 10
```

The notebook `M2.ipynb` contains the same workflow cell by cell; run it top to bottom from its
own folder if you prefer a notebook.

## Data preparation

- Input: Member 01's cleaned file at `M1-Aya/bank_marketing_cleaned.xlsx` (found by
  `m02_pipeline.find_data()`; raw UCI file is a fallback).
- Target: `y` mapped to 1/0. Features `duration` and `campaign` are excluded because they are
  only known after/during the call (M1 made the same decision).
- **Train/test split:** stratified, 20% test, `random_state=42`, via `split_data()`.
- Every transformation is inside a scikit-learn `Pipeline`, so cross-validation cannot leak
  test-fold statistics. Numeric columns: median imputation + optional standardisation.
  Categorical columns: most-frequent imputation + one-hot encoding (`handle_unknown='ignore'`).

## Feature engineering (`reports/feature_log.md`)

- Added: `was_contacted_before`, `previous_success`, `has_any_loan`,
  `has_negative_balance`, `age_group`.
- Modified: `pdays` (never contacted → missing → median-imputed), `balance` (signed log),
  `previous` (capped at 10).
- Removed: `duration`, `campaign`, M1's duplicate `previously_contacted`.
- `unknown` is kept as a recorded category, not treated as missing.
- `reports/feature_engineering_comparison.csv` compares CV scores with and without these steps.

## Models and comparisons

Three algorithms with the same pipeline: Logistic Regression, Random Forest and
Hist Gradient Boosting.

- `model_comparison_baseline.csv`: **genuine sklearn defaults** (`class_weight=None`,
  only `random_state` fixed), 5-fold stratified CV. ROC-AUC, PR-AUC, precision, recall, F1 and
  runtime are recorded.
- `imbalance_comparison.csv`: separate `class_weight='balanced'` experiment — never presented
  as a default baseline. The positive class is only ~11.7%, so the balanced variants are tuned.
- `hyperparameter_tuning_results.csv`: RandomizedSearchCV (ROC-AUC objective) on the train split.
- `model_comparison_final.csv`: default vs tuned re-scored on different CV folds
  (`random_state=7`) to reduce selection bias. The best model is chosen from this
  train/validation evidence only.

## Saved artifacts and prediction API

`models/best_model.joblib` is the complete fitted pipeline (feature engineering + preprocessing
+ estimator), so it accepts **raw client rows**. `models/input_schema.json` is the exact input
contract generated from the training split (column names, numeric ranges/medians, allowed
categories). The three tuned pipelines are also saved separately.

```python
from Member_02_Model_Development.predict import predict_client, predict_batch

result = predict_client({...})            # raw fields only; returns label + ranking score
scored = predict_batch(list_of_dicts)     # adds score, rank (1 = contact first), priority tier
```

`validate_input()` blocks missing/unexpected categorical fields and non-numeric values with
clear messages; out-of-training-range values produce warnings.

**Important:** tuned models use class weighting, therefore `predict_proba` values are ranking
scores, not calibrated probabilities. Do not quote them as subscription chances.
