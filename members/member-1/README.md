# Member 1 — Data understanding

## Role

Own the dataset contract and the exploratory-analysis outline. Other members depend on the column names, label definition, and leakage notes that this role records.

## Files

- `docs/DATASET.md`
- `data/README.md`
- `src/data_loader.py`
- `notebooks/01_data_understanding.ipynb`
- `notebooks/02_exploratory_analysis.ipynb`
- `tests/test_data_loader.py`

## Current template duties

- Keep the data folders empty apart from `.gitkeep`
- Describe the intended table without adding a file
- Leave the loader and notebooks as placeholders

## Later duties

- Obtain the dataset outside Git and document its source and license
- Implement `load_raw_data` so it returns the agreed table
- Fill the exploratory notebook with quality checks and class balance
- Flag columns that are identifiers or that would not be known before conversion
