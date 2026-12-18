# Task distribution

Three members share one repository. Each member has a primary folder set so work can proceed in parallel. Shared files (`README.md`, `config.py`, `requirements.txt`, and this `docs/` folder) change through agreement in the group.

## Member 1 — Data understanding

Owns:

- `members/member-1/README.md`
- `data/README.md`
- `docs/DATASET.md`
- `src/data_loader.py`
- `notebooks/01_data_understanding.ipynb`
- `notebooks/02_exploratory_analysis.ipynb`
- `tests/test_data_loader.py`

Later work: document the real schema, load the local file through the data-loader module, and describe quality issues. Do not commit the dataset.

## Member 2 — Preprocessing and features

Owns:

- `members/member-2/README.md`
- `src/preprocessing.py`
- `src/feature_engineering.py`
- `notebooks/03_preprocessing.ipynb`
- `notebooks/04_feature_engineering.ipynb`
- `tests/test_preprocessing.py`
- `tests/test_feature_engineering.py`

Later work: define cleaning rules, encodings, and features that are available at scoring time. Keep leakage notes in `docs/DATASET.md` when a risky column is found.

## Member 3 — Modeling, ranking, explanation, and dashboard

Owns:

- `members/member-3/README.md`
- `src/modeling.py`
- `src/evaluation.py`
- `src/explainability.py`
- `src/prioritization.py`
- `src/dashboard.py`
- `app/streamlit_app.py`
- `app/README.md`
- `notebooks/05_modeling.ipynb`
- `notebooks/06_evaluation_and_prioritization.ipynb`
- `notebooks/07_explainability.ipynb`
- `tests/test_modeling.py`
- `tests/test_evaluation.py`
- `tests/test_prioritization.py`
- `docs/EVALUATION_PLAN.md`
- `docs/METHODOLOGY.md`

Later work: train and compare models, rank leads, explain scores, and only then build the Streamlit dashboard. Deployment is out of scope until the group explicitly adds it.

## Shared order of work

1. Member 1 confirms the dataset contract.
2. Member 2 implements transforms against that contract.
3. Member 3 models only columns that Member 2 marks as safe.
4. All three update the root README when a phase moves from template to implemented.

## Handoff checklist

- [ ] Dataset source, license, and label definition written
- [ ] Raw data kept local and ignored by Git
- [ ] Preprocessing fit on training rows only
- [ ] Metrics match `docs/EVALUATION_PLAN.md`
- [ ] Dashboard still a placeholder until model artifacts exist
