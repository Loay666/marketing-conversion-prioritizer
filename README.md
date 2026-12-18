# Marketing Conversion Prioritizer

University project template for ranking marketing leads by conversion priority.

This repository is **structure and documentation only**. It does not contain a dataset, trained models, exploratory results, predictions, SHAP values, or a working dashboard.

Public repository: https://github.com/Loay666/marketing-conversion-prioritizer

## Problem to solve later

A marketing team contacts many leads and cannot treat every lead equally. The later implementation should estimate which leads are more likely to convert and order them so outreach effort goes to the highest-priority prospects first.

The intended learning task is binary classification of conversion, followed by a ranking step. No modeling is included in this template.

## Members

| Member | Responsibility |
| --- | --- |
| Member 1 | Data understanding, dataset notes, and exploratory-analysis notebooks |
| Member 2 | Preprocessing, feature-engineering placeholders, and related tests |
| Member 3 | Modeling, evaluation, prioritization, explainability, and dashboard placeholders |

Task ownership is written in [docs/TASK_DISTRIBUTION.md](docs/TASK_DISTRIBUTION.md) and in each member README under [members/](members/).

## Repository layout

```text
MARKETING-CONVERSION-PRIORITIZER/
├── app/                  Dashboard entry placeholder
├── data/                 Empty raw and processed data folders
├── docs/                 Project documentation
├── members/              Member-specific READMEs
├── models/               Empty folder for future artifacts
├── notebooks/            Heading-and-TODO notebooks
├── src/                  Python module placeholders
├── tests/                Test templates
├── config.py             Setting placeholders
├── requirements.txt      Packages for a later phase
├── pytest.ini
├── .gitignore
└── README.md
```

## What this template intentionally leaves undone

- Obtaining or loading the dataset
- Cleaning, exploratory analysis, and feature engineering
- Training, tuning, and evaluating models
- Producing predictions or SHAP explanations
- Building or deploying a Streamlit application

## Suggested next phase

1. Choose and document the dataset in `docs/DATASET.md`.
2. Keep raw files in `data/raw/` and do not commit them.
3. Implement one module at a time, following the member ownership table.
4. Fill the notebooks only when the corresponding module exists.

## Template status

Phase: template  
Default branch: `main`  
Dataset included: no
