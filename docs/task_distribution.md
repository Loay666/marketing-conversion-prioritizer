# Task distribution

Three members share one `main` branch. Paths below are the ownership boundaries.

## Member 01 — Data understanding, cleaning, and EDA

Owns `Member_01_Data_EDA/`.

- Problem definition (`notebooks/01_problem_definition.ipynb`)
- Data understanding (`notebooks/02_data_understanding.ipynb`, `src/data_loader.py`)
- Data cleaning (`notebooks/03_data_cleaning.ipynb`, `src/data_cleaning.py`)
- Exploratory data analysis (`notebooks/04_exploratory_data_analysis.ipynb`)
- Streamlit input validation (`streamlit_input.py`, `src/input_validation.py`)
- Tests: `tests/test_data_cleaning.py`, `tests/test_input_validation.py`
- Dataset notes in `data/README.md`

Later work starts only when `bank-full.csv` is stored locally and still not committed. The cleaned handoff must name the target `y`, keep the `pdays = -1` meaning intact, list the `unknown` policy, and pass rows to Member 02 without relying on `duration`.

## Member 02 — Model development

Owns `Member_02_Model_Development/`.

- Preprocessing (`notebooks/01_preprocessing.ipynb`, `src/preprocessing.py`)
- Feature engineering (`notebooks/02_feature_engineering.ipynb`, `src/feature_engineering.py`)
- Model development and baselines (`notebooks/03_baseline_models.ipynb`, `src/train.py`)
- Cross-validation (`notebooks/04_cross_validation.ipynb`)
- Hyperparameter tuning (`notebooks/05_hyperparameter_tuning.ipynb`)
- Model comparison (`src/model_comparison.py`)
- Prediction interface (`src/predict.py`)
- Test: `tests/test_preprocessing.py`, `tests/test_prediction.py`
- Empty `models/` folder for a future saved pipeline

Do not fit an encoder on the full table. Do not put `duration` in the feature list. Do not tune against the final hold-out.

## Member 03 — Evaluation and deployment

Owns `Member_03_Evaluation_Deployment/`.

- Model evaluation (`notebooks/01_model_evaluation.ipynb`, `src/evaluation.py`)
- Error analysis (`notebooks/02_error_analysis.ipynb`, `src/error_analysis.py`)
- Reliability analysis (`notebooks/03_reliability_analysis.ipynb`)
- Explainable AI with SHAP (`notebooks/04_explainable_ai.ipynb`, `src/explainability.py`)
- Streamlit results interface (`streamlit_results.py`)
- Deployment preparation (`src/deployment_utils.py`)
- Empty `outputs/figures/` and `outputs/reports/`

SHAP and deployment scripts stay as TODOs until Member 02 has a selected model. The results screen must read saved artifacts later. It must not refit the model.

## Shared files

`README.md`, `config.py`, `requirements.txt`, `.gitignore`, `app.py`, and `docs/` change only when the group agrees. `app.py` will later call Member 01's input checks and Member 03's results view. It is a placeholder now.

## Order

1. Member 01 locks the column contract, leakage rule, sentinel, and `unknown` policy.
2. Member 02 builds the training interface on that contract.
3. Member 03 evaluates, explains, and prepares the results screen.
4. The group updates the root README when a phase leaves the template state.
