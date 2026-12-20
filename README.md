# Bank Marketing Conversion Prioritizer

Rank bank-marketing clients by how likely they are to subscribe to a term deposit, using
**only information known before the call** — so the campaign team contacts the most
promising clients first.

> **University ML project — rebuilt and integrated.**
> Model: tuned `HistGradientBoostingClassifier` (`class_weight="balanced"`).
> Test ROC-AUC **0.801** · Accuracy **0.825** at threshold 0.50 (verified baseline,
> reproduced bit-exactly) · Accuracy **0.871** / F1 **0.496** at the train-OOF-selected
> threshold 0.62.

---

## Table of contents

- [Problem & approach](#problem--approach)
- [Dataset](#dataset)
- [Results](#results)
- [Project structure](#project-structure)
- [Quick start](#quick-start)
- [Streamlit application](#streamlit-application)
- [Testing](#testing)
- [Reproducibility & methodology](#reproducibility--methodology)
- [Documentation](#documentation)
- [Team workspaces](#team-workspaces)
- [Credits & licence](#credits--licence)

---

## Problem & approach

The UCI Bank Marketing dataset contains 45,211 phone calls from a Portuguese retail bank;
only **11.70 %** of clients subscribed. Calling everyone wastes effort, and a model that
predicts "no" for everyone already scores 88.30 % accuracy — so accuracy alone is
meaningless.

The project therefore treats the task as **contact prioritisation**:

1. **Exclude leakage.** `duration` (call length) is only known after the call and is never
   used; `campaign` is excluded too. The pipeline enforces this with a leakage guard.
2. **Engineer pre-call features.** `was_contacted_before`, `previous_success`,
   `has_any_loan`, `has_negative_balance`, `age_group`, signed-log `balance`, recoded
   `pdays` — all inside the pipeline, fitted on training data only.
3. **Compare three algorithms** with 5-fold cross-validation on the training split:
   Logistic Regression, Random Forest and HistGradientBoosting (genuine defaults and tuned).
4. **Select on ranking quality** (CV ROC-AUC, PR-AUC tie-break), never on the test set.
5. **Choose the operating threshold on train out-of-fold scores** and report the
   accuracy / F1 / recall trade-off honestly.
6. **Explain every score** with SHAP (global importance + per-client contributions).
7. **Ship it**: a tested Streamlit app, a concise integration notebook, and full docs.

---

## Dataset

| | |
|---|---|
| Source | [UCI Bank Marketing (ID 222)](https://archive.ics.uci.edu/dataset/222/bank+marketing) — Moro, Cortez & Rita (2014), CC BY 4.0 |
| Modelling input | `Member_01_Data_EDA/bank_marketing_cleaned.xlsx` — 45,211 rows × 18 columns |
| Raw file (optional) | `data/bank-full.csv` — not committed; see [`data/README.md`](data/README.md) |
| Target | `y` — `yes` 5,289 (11.70 %) / `no` 39,922 (88.30 %) |
| Missing / duplicates | 0 / 0 |
| Features used | 14 pre-call columns (see [`docs/DATA_INSIGHTS.md`](docs/DATA_INSIGHTS.md)) |
| Excluded | `duration` (post-call), `campaign`, `previously_contacted` (re-derived) |

Three data-driven insights (full evidence in [`docs/DATA_INSIGHTS.md`](docs/DATA_INSIGHTS.md)):

1. **Classes are imbalanced** — a "always no" model scores 88.30 % accuracy; use ranking
   metrics and an explicit threshold.
2. **A successful previous campaign is the strongest signal** — `poutcome = success`
   converts at 64.73 % vs 9.16 % for `unknown` (7.1×).
3. **Channel and timing matter** — `cellular` 14.92 % vs `unknown` 4.07 %; May (13,766
   calls) converts at 6.72 %, March at 51.99 %.

---

## Results

### Final test set (9,043 untouched clients, seed 42)

| Threshold | Accuracy | Precision | Recall | F1 | Specificity | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.50 — baseline | 0.8252 | 0.3580 | 0.6229 | 0.4546 | 0.8520 | **0.8014** | 0.4575 |
| **0.62 — train-OOF F1-optimal** | **0.8708** | **0.4563** | 0.5425 | **0.4957** | **0.9143** | **0.8014** | 0.4575 |

Confusion matrix at 0.50: `TN 6803 · FP 1182 · FN 399 · TP 659`.
Raising the threshold to 0.62 cuts false positives by 42 % and raises accuracy by 4.6
points, at the cost of 85 more missed subscribers — a documented business trade-off, not a
free win. The threshold was chosen **without touching the test set**.

### Cross-validation on the training split (5-fold, seed 42)

| Algorithm | Tuned ROC-AUC | Tuned PR-AUC | Tuned F1 @0.50 | Fit time / fold |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.7682 | 0.4016 | 0.3853 | 0.36 s |
| Random Forest | 0.7884 | 0.4321 | 0.4468 | 5.86 s |
| **HistGradientBoosting** | **0.7955** | **0.4453** | **0.4472** | 3.85 s |

Full comparison, tuning, headroom analysis (LightGBM / CatBoost / blends give ≤ +0.002
AUC and are not shipped) and error analysis: [`docs/MODEL_EVALUATION.md`](docs/MODEL_EVALUATION.md).

> **Scores are ranking scores, not calibrated probabilities.** `class_weight="balanced"`
> shifts the scores; a score of 0.93 corresponds to ~70 % observed subscription. The app
> and all reports label the output accordingly.

### Top SHAP features

`contact_unknown` (0.264) · `previous_success` (0.214) · `has_any_loan` (0.180) ·
`contact_cellular` (0.168) · `balance` (0.143) · `month_may` (0.120) · `day` (0.119) ·
`age` (0.111). See [`docs/XAI_REPORT.md`](docs/XAI_REPORT.md).

---

## Project structure

```
marketing-conversion-prioritizer/
├── app.py                          # Streamlit application (5 sections)
├── config.py                       # single source of truth for paths & constants
├── Final_Project.ipynb             # short integration notebook (imports src.*, runs end-to-end)
├── requirements.txt                # verified, installable dependency ranges
├── pytest.ini
├── src/
│   ├── __init__.py                 # makes root + Member 02 importable
│   ├── data_loader.py              # dataset access, quality report, leakage audit, insights
│   ├── preprocessing.py            # leakage guard, pipeline access, encoded matrix
│   ├── feature_engineering.py      # feature catalogue + before/after CV comparison
│   ├── train.py                    # CV comparison of 3 algorithms, selection, threshold, save
│   ├── evaluate.py                 # final test evaluation, operating-point study, error analysis
│   ├── explainability.py           # SHAP global + corrected local examples
│   └── predict.py                  # single-client and batch prediction API
├── models/                         # best_model.joblib, input_schema.json, model_info.json, operating_point.json
├── outputs/
│   ├── reports/                    # metrics JSON, comparison CSVs, SHAP CSVs, error analysis
│   └── figures/                    # ROC, PR, confusion matrix, calibration, SHAP plots
├── tests/                          # 85 pytest tests (data, preprocessing, models, predictions, app, notebook)
├── docs/
│   ├── PROJECT_AUDIT.md            # what was wrong, what was fixed, integration risks
│   ├── DATA_INSIGHTS.md            # problem, data dictionary, cleaning, 5 insights, limitations
│   ├── MODEL_EVALUATION.md         # protocol, CV, test, threshold trade-off, errors, calibration
│   ├── XAI_REPORT.md               # SHAP method, global/local explanations, limitations
│   ├── MODEL_CARD.md               # intended use, metrics, fairness, limitations
│   ├── DEPLOYMENT_GUIDE.md         # local setup, Streamlit Cloud / HF Spaces / Docker
│   └── TEST_REPORT.md              # actual test run evidence
├── data/README.md                  # raw data source & download instructions
├── Member_01_Data_EDA/             # Member 01 workspace (read-only)
├── Member_02_Model_Development/    # Member 02 workspace (read-only)
└── Member_03_Evaluation_Deployment/# Member 03 workspace (read-only)
```

The three `Member_*` folders are the original team members' deliverables and are treated
as **read-only inputs**. All new code lives at the root and in `src/`, and all generated
artifacts go to `models/` and `outputs/`.

---

## Quick start

```bash
# 1. environment
python -m venv .venv
# Windows:  .\.venv\Scripts\Activate.ps1
# macOS/Linux:  source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# 2. run the app (uses the committed artifacts — no training needed)
streamlit run app.py
```

Reproduce the pipeline from scratch (optional, ~1 minute):

```bash
python -m src.train           # CV comparison + selection + threshold -> models/
python -m src.evaluate        # test metrics + error analysis + operating point -> outputs/
python -m src.explainability  # SHAP global + local -> outputs/
```

Python API:

```python
from src.predict import predict_client, predict_batch, load_schema

record = {
    "age": 35, "job": "management", "marital": "married", "education": "tertiary",
    "default": "no", "balance": 1500, "housing": "no", "loan": "no",
    "contact": "cellular", "day": 15, "month": "oct",
    "pdays": 92, "previous": 1, "poutcome": "success",
}
result = predict_client(record, threshold=0.62)
# {'prediction': 'yes', 'score': 0.95..., 'threshold': 0.62, 'warnings': [], 'note': '...'}
```

`predict_client` validates types, allowed categories and ranges; `predict_batch` (and
`score_frame`) accepts a CSV/DataFrame, ignores post-call columns with a warning, and
returns scores, ranks and priority bands.

---

## Streamlit application

`streamlit run app.py` → <http://localhost:8501>

| Section | Features |
|---|---|
| **Overview** | model summary, test metrics, "ranking score not probability" notice, dataset facts |
| **Client Input & Prediction** | 14-field validated form, threshold slider (default 0.50, shows the OOF 0.62 outcome), ranking score, priority band, live SHAP explanation, CSV batch upload with ranked output and download |
| **Explainability** | global importance bar chart, SHAP beeswarm, saved true-positive / false-positive waterfalls, live local explanation for the last scored client, full report |
| **Model Performance** | test metrics, operating-point trade-off table, CV model comparison, confusion matrix, ROC / PR / score-distribution curves, error analysis by group with example false positives and negatives, reliability diagram with "not calibrated" notice |
| **Data & Insights** | raw-vs-cleaned quality table, leakage audit, data-driven insights, feature-engineering catalogue, preprocessing steps |

**Graceful error handling:** every panel checks that its artifact exists and shows a
message naming the command that regenerates it (`python -m src.train`, `python -m
src.evaluate`, `python -m src.explainability`) instead of crashing. Invalid inputs are
rejected with a clear message; out-of-range values and unknown categories produce warnings.
Missing-artifact behaviour is covered by tests.

---

## Testing

```bash
python -m pytest -q
```

| Module | What it verifies |
|---|---|
| `tests/test_data.py` | dataset shape/columns/target balance, zero missing & duplicates, split determinism & disjointness, quality report, leakage audit, insights |
| `tests/test_preprocessing.py` | leakage guard, stateless feature engineering, pdays/balance transforms, pipeline structure, train-only fitting, unseen-category handling, scaler only for linear models |
| `tests/test_models.py` | artifacts, schema contract, 3-algorithm comparison, tuning improves or matches, **bit-exact reproduction of the committed baseline metrics**, accuracy floor, operating-point study, XAI artifacts |
| `tests/test_predictions.py` | prediction contract, threshold behaviour, determinism, column-order invariance, validation errors/warnings, `duration` has zero influence on scores, local SHAP, saved local examples are distinct and correct |
| `tests/test_app.py` | Streamlit `AppTest`: startup, all 5 sections, form submission, threshold slider, explainability flow, missing-model and missing-metrics handling |
| `tests/test_notebook.py` | notebook is short and non-destructive; executes end-to-end with zero error outputs and reproduces the baseline |

Actual results of the latest full run: [`docs/TEST_REPORT.md`](docs/TEST_REPORT.md).

---

## Reproducibility & methodology

- **One official split** (`test_size=0.2`, stratified, `random_state=42`) rebuilt by
  `m02_pipeline.split_data`, so the test rows are exactly the ones the baseline was
  evaluated on.
- **No leakage:** feature engineering, imputation, encoding and scaling all live inside the
  saved `Pipeline`; the test split is never loaded by `src/train.py`.
- **No test-set tuning:** hyper-parameters come from Member 02's train-only
  `RandomizedSearchCV`; the operating threshold is selected on train out-of-fold scores.
- **Bit-exact baseline:** at threshold 0.50 the root pipeline reproduces
  `accuracy 0.8251686387260865`, `roc_auc 0.8013774645986745`,
  `pr_auc 0.45745970638046185` and confusion matrix `[[6803, 1182], [399, 659]]`.
- **Fixed seeds everywhere** (42), deterministic artifacts.
- **Environment:** Python 3.11.2, scikit-learn 1.9.0, pandas 2.3.3, numpy 2.4.4,
  shap 0.51.0, streamlit 1.68.0.

---

## Documentation

| Document | Contents |
|---|---|
| [`docs/PROJECT_AUDIT.md`](docs/PROJECT_AUDIT.md) | audit of the original repository: what was wrong, what was already correct, leakage review, headroom analysis, integration risks |
| [`docs/DATA_INSIGHTS.md`](docs/DATA_INSIGHTS.md) | problem definition, data source & dictionary, before/after cleaning, five evidence-backed insights, leakage audit, limitations |
| [`docs/MODEL_EVALUATION.md`](docs/MODEL_EVALUATION.md) | protocol, CV comparison of three algorithms, tuning, final test metrics, operating-point trade-off, threshold sweep, error analysis, reliability, baseline vs final |
| [`docs/XAI_REPORT.md`](docs/XAI_REPORT.md) | SHAP method, global importance, directional analysis, two local examples, appropriate/inappropriate uses, limitations |
| [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) | intended use, factors, metrics, subgroup behaviour, ethical considerations, limitations |
| [`docs/DEPLOYMENT_GUIDE.md`](docs/DEPLOYMENT_GUIDE.md) | local setup, Streamlit Cloud / Hugging Face Spaces / Docker, git publishing, troubleshooting |
| [`docs/TEST_REPORT.md`](docs/TEST_REPORT.md) | exact commands and results of the full test run |

---

## Team workspaces

| Folder | Owner | Contents |
|---|---|---|
| `Member_01_Data_EDA/` | Member 01 | EDA notebook, cleaned dataset (`bank_marketing_cleaned.xlsx`), insights report, form prototype |
| `Member_02_Model_Development/` | Member 02 | pipeline definition, training/tuning scripts, prediction function, fitted models, baseline reports |
| `Member_03_Evaluation_Deployment/` | Member 03 | evaluation, error analysis, SHAP explainability scripts, reports and visualizations |

These folders were **not modified** during the rebuild (verified by SHA-256 before/after);
the root `src/` package reuses their functions and artifacts read-only.

---

## Credits & licence

- **Dataset:** S. Moro, P. Cortez and P. Rita, *A Data-Driven Approach to Predict the
  Success of Bank Telemarketing*, Decision Support Systems 62:22–31, 2014. UCI Machine
  Learning Repository, CC BY 4.0.
- **Code:** university course project. Reuse for educational purposes with attribution.
