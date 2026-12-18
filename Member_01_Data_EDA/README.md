# Member 01 — Data understanding, cleaning, and EDA

## Role

Lock the meaning of `bank-full.csv` before anyone models it. Own problem definition, data understanding, cleaning, exploratory analysis, and the input checks the future application will use.

## Files

| Path | Purpose |
| --- | --- |
| `notebooks/01_problem_definition.ipynb` | Question, label, and pre-contact decision |
| `notebooks/02_data_understanding.ipynb` | Schema, `unknown`, `pdays`, leakage |
| `notebooks/03_data_cleaning.ipynb` | Cleaning plan |
| `notebooks/04_exploratory_data_analysis.ipynb` | EDA plan |
| `src/data_loader.py` | Later local read of `bank-full.csv` |
| `src/data_cleaning.py` | Later cleaning rules |
| `src/input_validation.py` | Later checks for form input |
| `streamlit_input.py` | Later input screen |
| `outputs/figures/` | Empty until EDA figures exist |
| `outputs/reports/` | Empty until written profiles exist |

Shared dataset write-up: `data/README.md`. Tests: `tests/test_data_cleaning.py`, `tests/test_input_validation.py`.

## Fixed facts to protect

- Target column is `y`.
- `duration` leaks the target for a pre-contact ranker.
- `pdays = -1` means no previous campaign contact.
- `unknown` is a category on `job`, `education`, `contact`, and `poutcome`.

## Template limit

Do not download the CSV, do not profile rows, and do not start the input screen in this phase.
