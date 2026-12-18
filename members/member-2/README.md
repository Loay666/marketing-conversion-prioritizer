# Member 2 — Preprocessing and features

## Role

Turn the raw lead table into a modeling table that can be rebuilt from the training split. Do not start this coding until Member 1 has named the target and the unsafe columns.

## Files

- `src/preprocessing.py`
- `src/feature_engineering.py`
- `notebooks/03_preprocessing.ipynb`
- `notebooks/04_feature_engineering.ipynb`
- `tests/test_preprocessing.py`
- `tests/test_feature_engineering.py`

## Current template duties

- Leave cleaning, encoding, and feature functions unimplemented
- Keep the notebooks as headings and TODOs

## Later duties

- Document each cleaning rule before coding it
- Fit learned transforms on training data only
- Add features a marketer can explain
- Update `config.py` feature placeholders when the column list is stable
- Cover the public functions with tests that do not require the full source dataset in Git
