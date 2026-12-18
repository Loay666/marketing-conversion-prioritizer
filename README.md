# Marketing Conversion Prioritizer

University template for deciding which bank clients to contact first.

The learning task is binary classification on the UCI Bank Marketing file `bank-full.csv`, then a ranking of clients by predicted subscription chance. This repository is structure and documentation only. It does not contain the dataset, a fitted model, charts, predictions, SHAP values, or a working application.

Public repository: https://github.com/Loay666/marketing-conversion-prioritizer

Local folder name: `MACHINE-LEARNING-PROJECT`. The GitHub repository name stays `marketing-conversion-prioritizer`.

## Members

| Member | Scope |
| --- | --- |
| Member 01 | Data understanding, cleaning, and exploratory analysis, plus input checks for the future application |
| Member 02 | Preprocessing, features, model development, cross-validation, tuning, comparison, and the prediction interface |
| Member 03 | Evaluation, error analysis, reliability, explainable AI, the results screen, and deployment preparation |

Details: [docs/task_distribution.md](docs/task_distribution.md).

## Dataset contract

Documented in [data/README.md](data/README.md) and [docs/project_requirements.md](docs/project_requirements.md).

- Source file to obtain later: UCI `bank-full.csv`. It is not in Git.
- Target: `y` (`yes` / `no`), whether the client subscribed a term deposit.
- Task: binary classification used to prioritize who to contact.
- Exclude `duration` from pre-contact features because it is known only after the call.
- `pdays = -1` means the client was not contacted in a previous campaign.
- The category `unknown` is a recorded level on `job`, `education`, `contact`, and `poutcome`.

## Layout

```text
MACHINE-LEARNING-PROJECT/
├── README.md
├── requirements.txt
├── .gitignore
├── config.py
├── data/
│   ├── raw/
│   ├── processed/
│   └── README.md
├── Member_01_Data_EDA/
├── Member_02_Model_Development/
├── Member_03_Evaluation_Deployment/
├── app.py
├── docs/
└── tests/
```

Empty data, model, and report folders contain a `.gitkeep` file so Git retains them. Those folders must stay free of datasets and fitted models in this template.

## Not in this delivery

- Downloading or loading `bank-full.csv`
- Cleaning, exploratory analysis, or feature engineering
- Training, tuning, scoring, or explaining a model
- A functional Streamlit application or any deployment

## Status

Phase: template. Branch: `main`. Dataset included: no.
