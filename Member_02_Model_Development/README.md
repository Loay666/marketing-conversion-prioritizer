# Member 02 — Model development

## Role

Turn Member 01's cleaned table into a compared, validated classifier and a prediction function. Own preprocessing, feature engineering, baselines, cross-validation, hyperparameter tuning, model comparison, and the prediction interface.

## Files

| Path | Purpose |
| --- | --- |
| `notebooks/01_preprocessing.ipynb` | Train-only transforms |
| `notebooks/02_feature_engineering.ipynb` | Pre-contact features |
| `notebooks/03_baseline_models.ipynb` | Untuned reference models |
| `notebooks/04_cross_validation.ipynb` | Shared validation plan |
| `notebooks/05_hyperparameter_tuning.ipynb` | Search after the baseline |
| `src/preprocessing.py` | Later transform pipeline |
| `src/feature_engineering.py` | Later feature table |
| `src/train.py` | Later fitting entry |
| `src/model_comparison.py` | Later comparison table |
| `src/predict.py` | Later scoring entry |
| `models/` | Empty folder for a future saved pipeline |
| `outputs/reports/` | Empty until comparison notes exist |

Tests: `tests/test_preprocessing.py`, `tests/test_prediction.py`.

## Fixed constraints

- Do not train on `duration`.
- Do not encode `pdays = -1` as a real day count.
- Fit learned steps on training folds only.
- Select the model with validation results, then hand it to Member 03 for a single test evaluation.

## Template limit

No splits, no estimators, and no saved model file are included.
