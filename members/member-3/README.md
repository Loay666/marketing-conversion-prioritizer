# Member 3 — Modeling, ranking, explanation, and dashboard

## Role

Own the path from a prepared table to a contact priority list, including the written evaluation plan and the future dashboard entry point.

## Files

- `docs/METHODOLOGY.md`
- `docs/EVALUATION_PLAN.md`
- `src/modeling.py`
- `src/evaluation.py`
- `src/prioritization.py`
- `src/explainability.py`
- `src/dashboard.py`
- `app/streamlit_app.py`
- `notebooks/05_modeling.ipynb`
- `notebooks/06_evaluation_and_prioritization.ipynb`
- `notebooks/07_explainability.ipynb`
- `tests/test_modeling.py`
- `tests/test_evaluation.py`
- `tests/test_prioritization.py`

## Current template duties

- Do not train, score, or explain a model
- Do not start Streamlit
- Leave notebooks as headings and TODOs

## Later duties

- Record a baseline before tuning
- Rank leads with `prioritize_leads` using scores from the selected model
- Add explanation plots only after predictions exist
- Build the dashboard against saved artifacts rather than training inside the app
