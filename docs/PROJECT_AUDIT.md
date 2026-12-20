# Project Audit — Marketing Conversion Prioritizer

**Audit date:** 2026-12-20
**Auditor role:** Senior ML Engineer / ML Architect / QA / XAI / Repo Maintainer
**Scope:** complete repository, with the three Member workspaces inspected read-only.

---

## 1. What was on disk when the audit started

```
ML Project/
├── M1-Aya/                              # Member 01 workspace (protected)
│   ├── Data_&_EDA_.ipynb                # 1.1 MB, 44 cells (Colab notebook)
│   ├── bank_marketing_cleaned.xlsx      # 45,211 x 18, the only modelling input
│   ├── Data_Insights_Report.txt
│   └── app (1).py                       # M1's Streamlit form prototype
├── Member_02_Model_Development/         # Member 02 workspace (protected)
│   ├── m02_pipeline.py                  # data load, official split, FE, preprocessor
│   ├── feature_engineering.py           # an alternative, unused FE module
│   ├── train_models.py                  # baselines, imbalance study, tuning, save
│   ├── predict.py                       # schema validation + predict_client/batch
│   ├── M2.ipynb
│   ├── models/                          # best_model + 3 tuned + schema + info
│   └── reports/                         # 6 comparison CSVs + feature log
├── Member_03_Evaluation_XAI_Deployment/ # Member 03 workspace (protected)
│   ├── evaluation.py                    # one-off final test evaluation
│   ├── error_analysis.py                # grouped error analysis
│   ├── explainability.py                # SHAP global + local
│   ├── reports/                         # 20 artifacts incl. test_predictions.csv
│   └── visualizations/                  # 11 PNGs
├── app/app.py                           # Streamlit app (10 KB)
├── data/bank-full.csv, bank-names.txt   # raw UCI data (untracked)
├── Final_Project.ipynb                  # 45 cells, 79 KB
├── README.md
├── requirements.txt
└── .gitignore
```

**Not a git repository.** There was no `.git` directory, so there was no branch, no
history, no remote and no diff capability locally. GitHub `main` was at `869d1c1` with a
*different* layout (`Member_01_Data_EDA/`, `Member_03_Evaluation_Deployment/`, root
`app.py`, `config.py`, `docs/`, `tests/`). The local working copy had been re-organised
after that commit and was never re-committed.

---

## 2. Current architecture (how the three members connect)

```
Member_01_Data_EDA/bank_marketing_cleaned.xlsx
        │
        │  m02_pipeline.find_data() -> load_data()  (y: yes=1 / no=0)
        ▼
m02_pipeline.split_data()   train_test_split(test_size=0.2, stratify=y, random_state=42)
        │                    -> 36,168 train / 9,043 test
        ├─────────────────────────────► Member 02 ONLY sees the train split
        │
        ▼
Pipeline(fe=FunctionTransformer(m02_pipeline.engineer_features),
         pre=ColumnTransformer(median-impute + StandardScaler on numerics,
                               mode-impute + OneHotEncoder on categoricals),
         model=<estimator>)
        │
        ▼
models/best_model.joblib  +  input_schema.json  +  model_info.json
        │
        ├──► Member 03: evaluation.py / error_analysis.py / explainability.py
        │              -> reports/ + visualizations/
        │
        └──► app/app.py (predict.py) -> Streamlit UI
```

Because *all* preprocessing lives inside the `Pipeline`, the saved artifact accepts
**raw client rows** and cross-validation cannot leak. The test split is rebuilt by
`split_data()` with the same seed, so Member 03 evaluates exactly the rows Member 02
never touched.

### Verified baseline (reproduced bit-exactly during the audit)

| Item | Value |
|---|---|
| Dataset | `Member_01_Data_EDA/bank_marketing_cleaned.xlsx` — 45,211 × 18 |
| Target | `y` — 39,922 no (88.30 %) / 5,289 yes (11.70 %) |
| Missing / duplicates | 0 / 0 |
| Split | `random_state=42`, `test_size=0.2`, stratified |
| Selected model | `HistGradientBoosting`, `class_weight='balanced'` |
| Hyper-parameters | lr 0.02918, max_iter 300, max_leaf_nodes 31, min_samples_leaf 50, l2 0.28016 |
| Decision threshold | 0.50 |

Re-run of the saved artifact on the rebuilt test split:

| Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Specificity |
|---:|---:|---:|---:|---:|---:|---:|
| 0.825169 | 0.357958 | 0.622873 | 0.454640 | 0.801377 | 0.457460 | 0.851972 |

Confusion matrix `[[TN 6803, FP 1182], [FN 399, TP 659]]` — **identical to the committed
`test_metrics.json`**. The baseline is reproducible.

---

## 3. What was already correct (do not rebuild)

- Leakage-free design: `duration` (post-call) and `campaign` (current-campaign) excluded;
  every learned transform fitted inside the pipeline.
- One official split, shared by M2 and M3, with a fixed seed.
- Genuine sklearn-default baselines reported **separately** from the
  `class_weight='balanced'` experiment — methodologically honest.
- Default vs tuned models re-scored on *different* CV folds (`random_state=7`) to reduce
  selection bias. This is better than most student projects.
- Model selection uses train-only evidence; the test set is evaluated once.
- `predict_proba` is explicitly documented as a **ranking score, not a calibrated
  probability** (class weighting shifts it). Correct and rare.
- SHAP is computed on the pipeline's own encoded matrix, with a permutation fallback.
- Reproducible artifacts: `model_info.json` records params, seed, and selection evidence.

---

## 4. Problems found

### Critical (project would not run from a clean checkout)

| # | Problem | Evidence | Consequence |
|---|---|---|---|
| C1 | `requirements.txt` pins versions that **do not exist** | `scipy==1.18.0` (max 1.17.1), `shap==0.54.1` (max 0.51.0), `nbconvert==7.17.1`, `pandas==3.0.3` | `pip install -r requirements.txt` fails → nobody can reproduce the project |
| C2 | `Final_Project.ipynb` is destructive | it `%%writefile`s `feature_engineering.py`, `evaluation.py`, `predict.py` **into the protected Member folders**, `unlink()`s `Member_02_Model_Development/M2.ipynb`, and moves model artifacts into `archive/` | violates the read-only rule; a second run behaves differently from the first |
| C3 | No `src/` package | logic exists only inside member scripts + notebook + app | nothing importable to test; three copies of the same rules |
| C4 | No `tests/` locally | GitHub has four ~300-byte template stubs | zero automated verification |
| C5 | No local git repository | no `.git` | no diff, no rollback, delivery depends on manual re-upload |

### Significant

| # | Problem | Detail |
|---|---|---|
| S1 | Notebook is a second implementation, not an integration demo | 45 cells that re-derive the FE module, preprocessor, search spaces, calibration and the prediction API instead of importing them |
| S2 | Two divergent Streamlit apps | `app/app.py` (local) vs root `app.py` (GitHub); spec asks for root `app.py` |
| S3 | App clamps inputs to the training range | `st.number_input(min_value=spec["min"], max_value=spec["max"])` means the "outside training range" warning in `predict.validate_input` can **never** fire |
| S4 | No threshold control in the app | the operating point is hard-coded to 0.50 and cannot be explored |
| S5 | Threshold 0.50 is unjustified | under `class_weight='balanced'` the score is shifted, so 0.50 is arbitrary; no train-OOF-justified operating point was selected |
| S6 | Missing root deliverables | `src/`, `config.py`, `models/`, `outputs/`, `docs/` all absent |
| S7 | No deployment guide | no local/online instructions, no Streamlit Cloud notes |
| S8 | `app/__pycache__/app.cpython-312.pyc` present | committed byte-compiled junk |
| S9 | `data/` incomplete | `data/bank-full.csv` untracked; no `data/README.md`, `raw/`, `processed/` |
| S10 | README inaccuracies | claims Python 3.12 (actual 3.11.2) and "24 cells" (actual 45); pins wrong library versions |

### Minor / documented limitations

| # | Problem | Handling |
|---|---|---|
| M1 | `Data_&_EDA_.ipynb` starts with `from google.colab import files; files.upload()` | **protected** — cannot be edited. Workaround: all downstream code reads the committed `bank_marketing_cleaned.xlsx`; the notebook is not required to run |
| M2 | `feature_engineering.py` (`FeatureEngineerV2`, 21–37 features) is dead code | **protected** — not imported by `m02_pipeline` or `train_models`. Left untouched, noted as unused |
| M3 | `explainability.py` uses `check_additivity=False` for HistGradientBoosting | **protected** — legitimate SHAP/HGB compatibility workaround, already documented in M3's own report |
| M4 | `campaign` is excluded although it is known at contact time | judgment call inherited from M1; kept for consistency with M1's input form, documented in the feature log |
| M5 | `predict_batch` priority bands are absolute score cut-offs, not relative ranks | acceptable; documented in the app |
| M6 | M2/M3 scripts write into their own folders | **protected** — therefore the new root pipeline must never import-and-run them; it re-implements only the thin glue it needs and reads their artifacts read-only |

### Duplication and unused code inventory

- `Member_02_Model_Development/feature_engineering.py` — **unused** (nothing imports it).
- `M1-Aya/app (1).py` — superseded by the real app; kept as M1's deliverable.
- `app/app.py` — superseded by root `app.py` (see §6).
- `Final_Project.ipynb` — full duplicate implementation; **deleted and rebuilt**.
- `Member_03_Evaluation_Deployment/src/*.py` on GitHub — 365–447 byte stubs that only
  `runpy` the parent scripts; superseded by root `src/`.

---

## 5. Feature-name / schema consistency check

| Check | Result |
|---|---|
| `input_schema.json` feature order | 14 raw client columns — matches `X_train` order after dropping `duration`, `campaign`, `previously_contacted` |
| `predict_client` → pipeline | `df[cols]` in schema order → `engineer_features` → `ColumnTransformer` (selector-based, order-independent) ✅ |
| Training vs inference preprocessing | identical, because both run inside the same fitted `Pipeline` ✅ |
| Column-order sensitivity | none — `make_column_selector` is used instead of positional slicing ✅ |
| `pdays` encoding | raw UCI uses `-1` = never contacted; M1's cleaned file uses `0`. `engineer_features` treats `pdays > 0` as "contacted" → works for both ✅ |
| Target encoding | `yes/no` → `1/0`; validated, raises on any other value ✅ |

**No schema or ordering inconsistency found.**

---

## 6. Data-leakage review

| Risk | Verdict |
|---|---|
| Post-call `duration` used as a feature | ✅ excluded |
| `campaign` (contacts during the current campaign) | ✅ excluded (conservative choice) |
| Target-derived feature | ✅ none |
| Imputation / encoding / scaling fitted before the split | ✅ all inside the `Pipeline` |
| Hyper-parameters chosen on the test set | ✅ no — `RandomizedSearchCV` on the train split only |
| Threshold chosen on the test set | ⚠️ **was 0.50 with no justification** → replaced by a train-OOF selection (see §7) |
| Model selected on the test set | ✅ no |
| Resampling before the split | ✅ no resampling used at all |
| Duplicate rows leaking across the split | ✅ 0 duplicates in the dataset |

**Evaluation methodology is scientifically sound**, with the single exception of the
unjustified threshold.

---

## 7. Performance-ceiling analysis (performed before changing anything)

The brief forbids an arbitrary accuracy drop, so the headroom was measured first, on the
**train split only**, with 5-fold stratified CV (`random_state=42`).

| Candidate | ROC-AUC | PR-AUC | Acc @0.50 | F1 @0.50 |
|---|---:|---:|---:|---:|
| HistGradientBoosting (baseline tuned) | 0.7954 | 0.4422 | 0.8217 | 0.4468 |
| LightGBM (balanced, tuned) | 0.7947 | 0.4445 | 0.8264 | 0.4512 |
| CatBoost (balanced, tuned) | 0.7935 | 0.4436 | 0.8262 | 0.4509 |
| LogisticRegression (balanced) | 0.7680 | 0.4002 | 0.7676 | 0.3864 |
| RandomForest (balanced, tuned) | 0.7842 | 0.4257 | 0.8540 | 0.4597 |
| Rank-blend HistGB+LGBM+CatBoost | 0.7974 | 0.4481 | — | — |

Feature-engineering variants (raw `pdays`, sentinel `pdays`, cyclical `month`,
interaction flags) moved AUC from 0.7955 to at most 0.7976.

**Conclusion.** Every gain is ≤ +0.002 ROC-AUC, well inside the ±0.003 fold standard
deviation. Without `duration` the ROC-AUC ceiling is ≈ 0.80, which is exactly where the
existing model sits. Adding LightGBM/CatBoost would add ~120 MB of dependencies for a
statistically invisible gain, so they are **not** shipped.

Therefore the honest strategy is:

1. **Keep** the verified model — accuracy is *maintained exactly*, never degraded.
2. **Fix the unjustified threshold** using train-only out-of-fold evidence, and publish
   the accuracy/F1/precision/recall trade-off explicitly instead of hiding it.
3. Spend the remaining effort on the things that were actually broken: reproducibility,
   packaging, tests, documentation, deployment.

---

## 8. Missing requirements (mapped to the acceptance criteria)

| Requirement | Status before this work |
|---|---|
| Problem definition / data understanding / source / licence | ⚠️ only in M1's notebook, not in project docs |
| Data cleaning with before/after comparison | ⚠️ done in M1, never summarised |
| Three data-driven insights | ⚠️ in `Data_Insights_Report.txt`, not evidenced in docs |
| Streamlit input validation | ⚠️ present but cannot trigger (S3) |
| Three algorithms, CV, runtime, tuning, default vs tuned | ✅ M2 |
| Serialisation + prediction function | ✅ M2 |
| Metrics, confusion matrix, error analysis, reliability, final test | ✅ M3 |
| Global + local XAI, visualisations, bias/limitations | ✅ M3 |
| Complete app with evaluation + XAI panels | ⚠️ partial (no threshold, no error panel) |
| `src/` package, `config.py`, `models/`, `outputs/` | ❌ missing |
| `tests/` with unit + integration coverage | ❌ missing |
| `docs/` (audit, insights, evaluation, XAI, model card, deployment) | ❌ missing |
| `docs/TEST_REPORT.md` | ❌ missing |
| Rebuilt, concise `Final_Project.ipynb` | ❌ the existing one is destructive |
| Correct `requirements.txt` | ❌ broken pins |
| Deployment guide (local + online) | ❌ missing |

---

## 9. Integration risks and mitigations

| Risk | Mitigation |
|---|---|
| Protected modules cannot be imported-and-run because they write into their own folders | Root `src/` **reuses** `m02_pipeline` (read-only functions) and only *reads* M2/M3 artifacts. It never calls `evaluation.py`, `error_analysis.py` or `explainability.py` |
| The saved `best_model.joblib` unpickles `m02_pipeline.engineer_features` | `src/config.py` puts `Member_02_Model_Development` on `sys.path` before any `joblib.load`, so the artifact loads from any entry point |
| Two possible folder names for Members 01/03 | `config.resolve()` accepts both `M1-Aya`/`Member_01_Data_EDA` and `Member_03_Evaluation_XAI_Deployment`/`Member_03_Evaluation_Deployment` |
| A fresh clone has no `bank_marketing_cleaned.xlsx` if LFS/quota drops it | `src/data_loader` falls back to `data/bank-full.csv` and then to the UCI download URL, with a clear error message |
| Streamlit Cloud cold start with a 638 KB model | acceptable; no LightGBM/CatBoost in `requirements.txt` |
| `shap` API drift | `src/explainability.py` tries TreeExplainer → LinearExplainer → Permutation, and degrades to a bar chart if `shap.plots` fails |

---

## 10. Implementation plan (what was executed next)

| Phase | Action |
|---|---|
| 1 | Rename `M1-Aya` → `Member_01_Data_EDA`, `Member_03_Evaluation_XAI_Deployment` → `Member_03_Evaluation_Deployment`; verify all 57 protected files by SHA-256 before/after (approved by the owner) |
| 2 | Add `config.py` (paths, constants, artifact resolution, threshold registry) |
| 3 | Add `src/` — `data_loader`, `preprocessing`, `feature_engineering`, `train`, `evaluate`, `explainability`, `predict` — reusing `m02_pipeline` as the single source of truth for the split and the transforms |
| 4 | `src/train.py` reproduces the baseline and writes root `models/` artifacts + `operating_point.json` |
| 5 | `src/evaluate.py` and `src/explainability.py` write to `outputs/` only |
| 6 | Rewrite `app.py` at the root (dashboard, prediction, explainability, evaluation, threshold control) |
| 7 | Delete `Final_Project.ipynb` and rebuild it as a ~12-cell integration notebook that imports `src` |
| 8 | Add `tests/` (data, preprocessing, models, predictions, app) and run everything |
| 9 | Add `docs/` — audit, data insights, model evaluation, XAI, model card, deployment guide, test report |
| 10 | Fix `requirements.txt` / `.gitignore` / `README.md`, commit and push |

---

## 11. Protected-workspace guarantee

| Directory | Files before | Files after | SHA-256 |
|---|---:|---:|---|
| `Member_01_Data_EDA/` | 4 | 4 | all identical |
| `Member_02_Model_Development/` | 18 | 18 | all identical |
| `Member_03_Evaluation_Deployment/` | 35 | 35 | all identical |

The only operation applied to these three folders was the approved **rename of the two
containers**. Not one byte inside them was created, modified or deleted. All new code
lives at the repository root and in `src/`, `docs/`, `tests/`, `models/`, `outputs/`.
