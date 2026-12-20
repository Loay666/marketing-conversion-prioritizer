# Bank Marketing Conversion Prediction & Prioritizer

Predict which bank-marketing clients will subscribe to a term deposit and **rank them for
contact** using a leakage-free machine-learning pipeline, SHAP explanations and a Streamlit app.

## 1. Project Overview

Banks contact many clients who are not interested in a term deposit. This project builds a
binary classifier for the UCI Bank Marketing dataset (`y`: `yes` = subscribed, `no` = not),
using only information known **before** the marketing call. The final deliverable is a saved
model that scores raw client records, plus a dashboard that shows predictions, explanations and
evaluation results.

## 2. Problem Statement & Objectives

- **Problem:** improve marketing efficiency by identifying likely subscribers in advance.
- **Objectives:** clean/explore data (M1); engineer features, compare and tune three classifiers
  without data leakage (M2); evaluate once on the untouched test set, analyse errors, assess
  reliability, explain predictions and deploy an app (M3).
- **Task:** binary classification + contact prioritisation (ranking).

## 3. Dataset

| Item | Detail |
|---|---|
| Raw file | `data/bank-full.csv` (UCI, semicolon-separated, 45,211 × 17) |
| Cleaned file | `M1-Aya/bank_marketing_cleaned.xlsx` (45,211 × 18) |
| Target | `y` → 1 (`yes`) / 0 (`no`) |
| Class balance | 39,922 no (88.30%) / 5,289 yes (11.70%) |
| Excluded by M1 | `duration`, `campaign` (only known after/during the call) |
| Derived by M1 | `previously_contacted` (`pdays > 0`; `pdays = -1` recoded to 0) |

`unknown` is a recorded category in this dataset (not missing data). Duplicates were checked,
invalid values inspected and valid outliers retained by Member 01.

## 4. Technologies

Python 3.12 · pandas 3.0 · NumPy 2.2 · scikit-learn 1.9 (Pipelines, ColumnTransformer,
StratifiedKFold, RandomizedSearchCV) · SHAP 0.54 · matplotlib/seaborn · joblib · Streamlit 1.68 ·
Jupyter/nbconvert · openpyxl.

## 5. Architecture & Responsibilities

| Member | Folder | Responsibility | Key outputs |
|---|---|---|---|
| 01 | `M1-Aya/` (preserved) | Data understanding, cleaning, EDA, insights, cleaned dataset | `bank_marketing_cleaned.xlsx`, `Data_&_EDA_.ipynb`, `Data_Insights_Report.txt` |
| 02 | `Member_02_Model_Development/` | Official split, feature engineering, pipelines, genuine baselines, imbalance study, tuning, selection, prediction API | `m02_pipeline.py`, `train_models.py`, `predict.py`, `models/`, `reports/`, `M2.ipynb` |
| 03 | `Member_03_Evaluation_XAI_Deployment/` | Final test evaluation, error/reliability analysis, SHAP, visual reports | `evaluation.py`, `error_analysis.py`, `explainability.py`, `reports/`, `visualizations/` |
| App | `app/app.py` | Streamlit UI consuming saved artifacts | No training inside the app |
| Consolidated | `Final_Project.ipynb` | Executable end-to-end presentation notebook | 24 cells, executed in order |

**Data flow:** `M1-Aya/bank_marketing_cleaned.xlsx` → `m02_pipeline.split_data()` (seed 42,
stratified 20% test) → train-only CV/tuning → `models/best_model.joblib` → M3 final test
evaluation + SHAP → Streamlit app and `Final_Project.ipynb`. The test split is never used for
model selection.

## 6. Model Development (Member 02)

- Three algorithms with identical preprocessing: Logistic Regression, Random Forest and
  Hist Gradient Boosting. Real sklearn-default baselines are reported separately from the
  `class_weight='balanced'` imbalance experiment.
- Feature engineering: added `was_contacted_before`, `previous_success`, `has_any_loan`,
  `has_negative_balance`, `age_group`; modified `pdays`, `balance`, `previous`; removed
  `duration`, `campaign` and M1's duplicate `previously_contacted`.
- All imputation/encoding/scaling happens **inside** pipelines → no cross-validation leakage.
- Tuning: RandomizedSearchCV (5 folds, 10 iterations, ROC-AUC objective) on the train split.
  Default vs tuned re-scored on different folds (`random_state=7`) to reduce selection bias.

**Train-only cross-validation results (actual):**

| Model | Genuine default ROC-AUC | Tuned ROC-AUC | Tuned PR-AUC |
|---|---:|---:|---:|
| LogisticRegression | 0.7674 | 0.7699 | 0.4035 |
| RandomForest | 0.7697 | 0.7885 | 0.4299 |
| **HistGradientBoosting (selected)** | **0.7944** | **0.7952** | **0.4417** |

## 7. Final Test Results (Member 03)

The selected fitted model was evaluated **once** on the untouched test split (9,043 clients):

| Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Specificity |
|---:|---:|---:|---:|---:|---:|---:|
| 0.8252 | 0.3580 | 0.6229 | 0.4546 | 0.8014 | 0.4575 | 0.8520 |

Confusion matrix: TP 659 · FP 1,182 · TN 6,803 · FN 399. Full details:
[`Member_03_Evaluation_XAI_Deployment/reports/evaluation_report.md`](Member_03_Evaluation_XAI_Deployment/reports/evaluation_report.md).

**Reliability:** the tuned model uses class weighting, so `predict_proba` outputs are
**ranking scores, not calibrated probabilities**. Train-only out-of-fold Brier score: 0.1578;
reliability diagram uses no test information.

## 8. Explainability

SHAP is computed on the encoded pipeline matrix (global mean |SHAP| + beeswarm; local waterfall
for individual clients; fallback to a permutation explainer when needed). Leading signals:
`contact_unknown` (0.264), `previous_success` (0.214), `has_any_loan` (0.180),
`contact_cellular` (0.168), `balance` (0.143). These associations agree with bank-marketing
domain knowledge but **do not prove causation**; see
[`explainability_report.md`](Member_03_Evaluation_XAI_Deployment/reports/explainability_report.md).

Examples of saved visualizations:
[ROC curve](Member_03_Evaluation_XAI_Deployment/visualizations/roc_curve.png) ·
[Confusion matrix](Member_03_Evaluation_XAI_Deployment/visualizations/confusion_matrix.png) ·
[Global importance](Member_03_Evaluation_XAI_Deployment/visualizations/global_feature_importance.png) ·
[SHAP summary](Member_03_Evaluation_XAI_Deployment/visualizations/shap_summary_beeswarm.png) ·
[Local waterfall](Member_03_Evaluation_XAI_Deployment/visualizations/shap_waterfall_true_positive.png).

## 9. Streamlit Application

The app loads the saved model and reports only — no training happens at runtime. Tabs:
Overview, Client Input & Prediction (single + batch CSV), Explainability and Model Performance.
Inputs are generated from `models/input_schema.json`, so widget columns always match the model.
The score is shown as a ranking score with a contact-priority band, never as a calibrated
probability.

## 10. Installation & How to Run

```bash
# from the project root
pip install -r requirements.txt

# 1) Member 02 (already executed; artifacts are committed) — optional re-run
python Member_02_Model_Development/train_models.py --cv 5 --n-iter 10

# 2) Member 03 evaluation / error analysis / XAI (already executed)
python Member_03_Evaluation_XAI_Deployment/evaluation.py
python Member_03_Evaluation_XAI_Deployment/error_analysis.py
python Member_03_Evaluation_XAI_Deployment/explainability.py

# 3) Launch the application
streamlit run app/app.py

# 4) Run the consolidated notebook
jupyter nbconvert --to notebook --execute --inplace Final_Project.ipynb
```

All paths are resolved relative to the project root (or the module's own location); run the
commands from the repository root. The raw `bank-full.csv` is intentionally not committed (the
template's `.gitignore` excludes datasets); download it from UCI into `data/` if you want the
final notebook to display the raw-data checks. The notebook also works without it by using M1's
committed cleaned file.

## 11. Repository Structure

```text
.
├── M1-Aya/                              # Member 01 (preserved)
│   ├── Data_&_EDA_.ipynb
│   ├── bank_marketing_cleaned.xlsx
│   ├── Data_Insights_Report.txt
│   └── app (1).py                       # original M1 input-validation prototype
├── data/                                # raw UCI dataset + column names
├── Member_02_Model_Development/
│   ├── M2.ipynb
│   ├── m02_pipeline.py
│   ├── train_models.py
│   ├── predict.py
│   ├── models/                          # best model, 3 tuned models, schema, info
│   ├── reports/                         # comparisons, tuning results, feature log
│   └── README.md
├── Member_03_Evaluation_XAI_Deployment/
│   ├── evaluation.py
│   ├── error_analysis.py
│   ├── explainability.py
│   ├── reports/                         # metrics, errors, reliability, SHAP artifacts
│   ├── visualizations/                  # PNG plots for the app/notebook
│   └── README.md
├── app/app.py
├── Final_Project.ipynb
├── requirements.txt
└── .gitignore
```

**GitHub mapping.** The existing remote template uses `Member_01_Data_EDA/` for Member 01,
`Member_03_Evaluation_Deployment/` for Member 03 and a root-level `app.py`. The local folders
`M1-Aya/`, `Member_03_Evaluation_XAI_Deployment/` and `app/app.py` map to those locations on
upload; the code resolves both folder names where needed.

## 12. Team Contributions

- **Member 01 (aya):** dataset acquisition, EDA, cleaning decisions, cleaned dataset, insights
  report and the original input-form prototype.
- **Member 02:** preprocessing/feature-engineering pipelines, genuine baselines, imbalance study,
  cross-validation, hyperparameter tuning, model selection, saved artifacts and prediction API.
- **Member 03:** one-off final test evaluation, threshold/error/reliability analysis, SHAP global
  and local explanations, visual reports, Streamlit application and consolidated notebook.
