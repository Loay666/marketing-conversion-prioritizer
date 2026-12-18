# Integration guide

The members meet at four contracts. None of these functions exist yet. The names below are the intended interfaces.

## Contract A — raw file

- Producer: Member 01, `Member_01_Data_EDA/src/data_loader.py`
- Consumer: Member 01 cleaning, then Member 02
- Input: `config.RAW_DATA_PATH` (`data/raw/bank-full.csv`)
- Output: the full UCI table, including `duration` and `y`, so cleaning can see every source column
- Rule: loading stays local. The CSV is not committed.

## Contract B — cleaned pre-contact table

- Producer: Member 01, `data_cleaning.py`
- Consumer: Member 02, `preprocessing.py`
- Output: rows that still contain `y`, with a written policy for `unknown` and for `pdays = -1`
- Rule: `duration` may remain in the cleaned archive for the leakage note, but Member 02 must not train on it. The modeling frame should omit it.
- Storage: `config.PROCESSED_DATA_PATH` when a file is written later

## Contract C — scores

- Producer: Member 02, `predict.py`, using a pipeline from `train.py` and the comparison choice in `model_comparison.py`
- Consumer: Member 03 evaluation, error analysis, reliability, SHAP, and the results screen
- Output: client identifiers (row index until a better key is defined), predicted label, and a subscription score
- Rule: prediction does not refit the model

## Contract D — application

- Entry: root `app.py`
- Input screen: `Member_01_Data_EDA/streamlit_input.py` calling `input_validation.py`
- Results screen: `Member_03_Evaluation_Deployment/streamlit_results.py`
- Shared settings: root `config.py`
- Rule: the application does not download data and does not call training code on each page load

## How to add code later

1. Implement one contract at a time and update the matching test template.
2. Keep notebook narrative beside the module, not as the only copy of the logic.
3. Put figures in the owning member's `outputs/figures/` folder and reports in `outputs/reports/`.
4. Do not import another member's private notebook. Import the `src` module.

## Template status of the wiring

`app.py`, both screen files, and every `src` file are descriptions and TODOs. Importing them must not start a server or read `bank-full.csv`.
