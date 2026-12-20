# Test Report

**Date:** 2026-12-20
**Code state tested:** final working tree (all files in `src/`, `app.py`, `config.py`,
`tests/`, `Final_Project.ipynb` as committed).
**Verdict:** ✅ **PASS** — 85 of 85 automated tests passed, static checks passed, notebook
executed end-to-end with zero error outputs, Streamlit server smoke test passed, protected
Member folders verified byte-identical.

Every result below is from an actual command run on this machine. Nothing is marked PASS
without execution.

---

## 1. Environment

| Component | Version |
|---|---|
| OS | Windows (win32) |
| Python | 3.11.2 |
| pytest | 9.2.0 |
| numpy | 2.4.4 |
| pandas | 2.3.3 |
| scipy | 1.17.1 |
| scikit-learn | 1.9.0 |
| shap | 0.51.0 |
| streamlit | 1.68.0 |
| nbclient | 0.11.0 |
| nbformat | 5.11.1 |
| nbconvert | 7.18.0 |
| joblib | 1.5.3 |
| openpyxl | 3.1.5 |

`pytest` and `nbconvert` were not present in the original environment and were installed
with `python -m pip install pytest nbconvert` before testing.

---

## 2. Summary of results

| # | Check | Command | Result | Evidence |
|---|---|---|---|---|
| 1 | Static compile of all project code | `python -m compileall -q config.py app.py src tests` | ✅ PASS | exit code 0 |
| 2 | Full test suite | `python -m pytest -q --durations=10` | ✅ PASS | **85 passed, 0 failed, 1 warning in 279.22 s**, exit code 0 |
| 3 | Notebook executed in place | `python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=900 Final_Project.ipynb` | ✅ PASS | exit code 0; 27 cells, 17 code cells, **0 error outputs** |
| 4 | Notebook executed as a test | `tests/test_notebook.py::test_notebook_executes_end_to_end` | ✅ PASS | 133.96 s; asserts no error outputs and baseline reproduced |
| 5 | Streamlit server smoke test | `python -m streamlit run app.py --server.headless=true --server.port=8599` | ✅ PASS | `/_stcore/health` → HTTP 200 `ok`; `/` → HTTP 200, 7,863 bytes; server stopped, port free |
| 6 | Protected Member folders | SHA-256 of all files, before vs after | ✅ PASS | **57 / 57 files byte-identical**; 0 new `.pyc` files |
| 7 | Baseline reproduction | `tests/test_models.py::test_saved_model_reproduces_committed_test_metrics` | ✅ PASS | all metrics equal to Member 03's committed values to `1e-12` |

---

## 3. Test suite breakdown

```
$ python -m pytest -q
........................................................................ [ 84%]
.............                                                            [100%]
85 passed, 1 warning in 279.22s (0:04:39)
```

| Module | Tests | Focus | Result |
|---|---:|---|---|
| `tests/test_data.py` | 13 | dataset location, shape (45,211 × 18), target counts (39,922 / 5,289), zero missing/duplicates, `unknown` kept as category, pdays encoding, stratified disjoint deterministic split (36,168 / 9,043), quality report raw vs cleaned, leakage audit, describe/unique values, ≥3 evidence-backed insights | ✅ 13 passed |
| `tests/test_preprocessing.py` | 17 | leakage guard raises on `duration` / `campaign`, stateless feature engineering, added/removed columns, pdays recoding for both encodings, signed-log balance, feature catalogue, feature order = schema order (14), pipeline structure `fe→pre→model`, valid scores, encoded matrix has no leakage columns, train-only fitting, unseen category ignored, scaler only for the linear model | ✅ 17 passed |
| `tests/test_models.py` | 18 | root artifacts exist, model is a complete pipeline (HistGradientBoosting), `model_info.json` completeness, schema contract (14 features, 3 ignored), 3-algorithm comparison with default & tuned columns and runtimes, tuning ≥ default ROC-AUC, **bit-exact baseline reproduction**, root metrics == Member 03 metrics, accuracy floor (≥ 0.8251, ROC-AUC ≥ 0.8013, recall ≥ 0.62), operating point is train-OOF and sane, operating-point test report uses the same model, default pipelines use `class_weight=None`, tuned pipelines load with `balanced`, selection & threshold helpers, CV table on a 1,500-row subset, feature-set comparison, XAI artifacts exist | ✅ 18 passed |
| `tests/test_predictions.py` | 21 | prediction contract, threshold behaviour, determinism, column-order invariance, batch ranking, single-dict batch, `score_frame` threshold, missing field / non-numeric / unknown category / out-of-range validation, post-call columns ignored with warning, **`duration` has zero effect on scores**, empty input rejected, priority bands, client template, metadata loaders, local SHAP explanation, saved local examples are distinct and correct, global importance | ✅ 21 passed |
| `tests/test_app.py` | 14 | Streamlit `AppTest`: app starts without exception, overview shows model & metrics, every one of the 5 sections renders, prediction form scores a client and shows local SHAP, threshold slider changes the prediction, explainability is graceful before scoring, explainability shows local explanation after scoring, performance section shows operating point / comparison / error analysis / reliability, missing model handled, missing metrics handled | ✅ 14 passed |
| `tests/test_notebook.py` | 2 | notebook is short (≤ 20 code cells), contains no destructive/Colab operations, imports `src.*`; notebook executes end-to-end with zero error outputs and reproduces baseline (`0.8251686387260865`, HistGradientBoosting, OOF threshold 0.62) | ✅ 2 passed |
| **Total** | **85** | | ✅ **85 passed** |

### Warning (benign)

```
tests/test_notebook.py::test_notebook_executes_end_to_end
  ...\zmq\_future.py:718: RuntimeWarning: Proactor event loop does not implement add_reader ...
```

This is a Windows/ZeroMQ asyncio notice raised by the Jupyter kernel transport, unrelated
to project code. No test failed and no notebook output was affected.

### Slowest tests (from `--durations=10`)

| Time | Test |
|---:|---|
| 133.96 s | `tests/test_notebook.py::test_notebook_executes_end_to_end` |
| 40.80 s | `tests/test_app.py::test_every_section_renders[Data & Insights]` |
| 28.07 s | `tests/test_data.py::test_at_least_three_evidence_backed_insights` |
| 16.84 s | `tests/test_models.py::test_cv_table_runs_on_a_small_subset` |
| 11.26 s | `tests/test_data.py::test_describe_and_unique_values` |

The suite is dominated by the notebook execution (full training + evaluation + SHAP) and
by repeated `.xlsx` reads; the remaining ~75 tests finish in about 50 s.

---

## 4. Pipeline runs (actual command output)

### `python -m src.train` (5-fold CV, train split only)

```
1) Genuine sklearn-default baselines (train CV)
  LogisticRegression     ROC-AUC=0.7674  PR-AUC=0.4034  F1=0.2824  (3.5s)
  RandomForest           ROC-AUC=0.7700  PR-AUC=0.4009  F1=0.3259  (6.2s)
  HistGradientBoosting   ROC-AUC=0.7950  PR-AUC=0.4391  F1=0.3351  (3.6s)

2) Tuned candidates (params from Member_02_Model_Development/models/*_tuned.joblib (validated params))
  LogisticRegression     ROC-AUC=0.7682  PR-AUC=0.4016  F1=0.3853  (0.7s)
  RandomForest           ROC-AUC=0.7884  PR-AUC=0.4321  F1=0.4468  (6.4s)
  HistGradientBoosting   ROC-AUC=0.7955  PR-AUC=0.4453  F1=0.4472  (5.2s)

3) Selected on train CV evidence: HistGradientBoosting
   Saved models\best_model.joblib (193 KB)
   Train-OOF F1-optimal threshold: 0.62 (F1 0.4861)
```

### `python -m src.evaluate` (untouched test split)

| Metric | Baseline @0.50 | Train-OOF @0.62 |
|---|---:|---:|
| Accuracy | 0.8252 | 0.8708 |
| Precision | 0.3580 | 0.4563 |
| Recall | 0.6229 | 0.5425 |
| F1 | 0.4546 | 0.4957 |
| ROC-AUC | 0.8014 | 0.8014 |
| PR-AUC | 0.4575 | 0.4575 |
| Specificity | 0.8520 | 0.9143 |
| Confusion matrix (TN/FP/FN/TP) | 6803 / 1182 / 399 / 659 | 7301 / 684 / 484 / 574 |

Baseline numbers are identical to Member 03's committed `test_metrics.json`
(`accuracy 0.8251686387260865`, `roc_auc 0.8013774645986745`,
`pr_auc 0.45745970638046185`).

### `python -m src.explainability` (SHAP)

Explainer kind `tree`; 57 encoded features; top features: `contact_unknown` 0.2644,
`previous_success` 0.2141, `has_any_loan` 0.1803, `contact_cellular` 0.1676, `balance`
0.1427. Local examples: true-positive test row 92 (score 0.953, actual yes) and
false-positive test row 8553 (score 0.952, actual no) — distinct clients.

---

## 5. Notebook execution evidence

```
$ python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=900 Final_Project.ipynb
[NbConvertApp] Writing 56197 bytes to Final_Project.ipynb     (exit code 0)

cells: 27 | code cells: 17 | error outputs: 0
```

The notebook was rebuilt from scratch after the original 45-cell destructive notebook was
deleted. It imports `src.*` and `config`, runs the pipeline end-to-end, and its text output
contains the reproduced baseline (`0.8251686387260865`) and the selected threshold
(`Train-OOF F1-optimal threshold: 0.62`).

`tests/test_notebook.py` additionally executes the notebook **in memory** on every test
run (so it does not overwrite the committed notebook) and asserts zero error outputs.

---

## 6. Streamlit smoke test evidence

```
$ python -m streamlit run app.py --server.headless=true --server.port=8599 --browser.gatherUsageStats=false
  You can now view your Streamlit app in your browser.
  Local URL: http://localhost:8599
health: 200 ok
root page: HTTP 200, 7863 bytes
port still listening: False
```

In addition, `tests/test_app.py` drives the real `app.py` through Streamlit's official
`AppTest` harness: startup, navigation to all five sections, submitting the prediction
form, moving the threshold slider to 0.95 (prediction flips to `NO`), viewing the local
SHAP explanation after scoring, and graceful handling when `models/` or `outputs/reports/`
are missing.

---

## 7. Protected-workspace verification

SHA-256 hashes of every file under the three Member folders were captured before any work
(after the owner-approved rename) and recomputed after the final test run.

| Directory | Files | SHA-256 status |
|---|---:|---|
| `Member_01_Data_EDA/` | 4 | ✅ identical |
| `Member_02_Model_Development/` | 18 | ✅ identical |
| `Member_03_Evaluation_Deployment/` | 35 | ✅ identical |
| **Total** | **57** | ✅ **57 / 57 byte-identical** |

Notes:

- The only operation on the folders themselves was the owner-approved rename
  (`M1-Aya` → `Member_01_Data_EDA`, `Member_03_Evaluation_XAI_Deployment` →
  `Member_03_Evaluation_Deployment`).
- Importing Member modules originally caused Python to add `.cpython-311.pyc` files to the
  **pre-existing** `__pycache__` folders (which already held `.cpython-312.pyc` files from
  before this work). Those new `.pyc` files were removed and `src/__init__.py` now sets
  `sys.dont_write_bytecode = True` and `PYTHONDONTWRITEBYTECODE=1` (inherited by joblib
  worker processes) before any Member module is imported. Verified after the final test
  run: **0** new `.pyc` files in the Member folders; pre-existing `.cpython-312.pyc` files
  untouched.
- All generated artifacts go to `models/` and `outputs/`; Member 03's evaluation,
  error-analysis and explainability modules are reused with their output paths redirected
  at runtime to `outputs/`.

---

## 8. Defects found and fixed during testing

| # | Found | Fix | Guard |
|---|---|---|---|
| 1 | `tests/test_preprocessing.py` accessed `named_transformers_` on an unfitted `ColumnTransformer` (`AttributeError`) | test rewritten to inspect `.transformers` on the unfitted preprocessor | test now passes |
| 2 | `test_root_reports_match_committed_baseline` compared floats for exact equality (differs by 1e-16 in `pr_auc`) | compare with `pytest.approx(abs=1e-12)` | test now passes |
| 3 | `test_three_default_pipelines_are_balanced_by_construction` compared `"RandomForest"` to `"RandomForestClassifier"` | compare with `startswith(name)` and `hasattr(predict_proba)` | test now passes |
| 4 | **Member 03 bug:** `explain_local` selected the "false positive" example as the highest-scoring client overall; because that client (row 92) is a true subscriber, both waterfalls showed the same client | Member 03 is read-only, so `src/explainability.py::explain_local_examples` re-selects the highest-scoring **non-subscriber** (row 8553) and regenerates the CSVs/figures in `outputs/` | `test_saved_local_examples_are_distinct_and_correct` |
| 5 | `insights()` insight 4 claimed `<30` was "the largest segment" and "near the average" — contradicted by the data (30–44 is largest; `<30` converts at 17.60 %) | wording rewritten to the actual numbers; insight 3 now reports month support counts | covered by `test_at_least_three_evidence_backed_insights` and docs review |
| 6 | Importing Member modules wrote `.cpython-311.pyc` files into the protected `__pycache__` folders | `sys.dont_write_bytecode = True` + `PYTHONDONTWRITEBYTECODE=1` in `src/__init__.py`; generated `.pyc` files removed | verified 0 new `.pyc` after final run |

---

## 9. What was **not** tested (and is therefore not claimed)

- **No live online deployment was performed.** Streamlit Community Cloud / Hugging Face
  Spaces / Docker instructions in `docs/DEPLOYMENT_GUIDE.md` are documented and were not
  executed from this machine.
- **No real-browser E2E test** (Playwright/Selenium). The app was exercised with Streamlit's
  official `AppTest` harness and a real headless server health check, not by clicking in a
  browser.
- **No load, concurrency or security testing** of the deployed app.
- **No chronological / out-of-time validation.** The official split is stratified random to
  stay comparable with Members 02 and 03; temporal generalisation is untested.
- **No fairness metric computed** beyond the subgroup recall/precision tables in
  `docs/MODEL_EVALUATION.md` §5 and `docs/MODEL_CARD.md` §4.4.
- **No automated test of `python -m src.train --tune`** (full `RandomizedSearchCV` re-run):
  the tuning code path is the same one Member 02 ran, but re-running the full search was not
  part of the automated suite (it takes several minutes). The default path (recorded tuned
  parameters) is tested and was run.
- **Raw-vs-cleaned quality row** depends on `data/bank-full.csv`, which is git-ignored and
  absent from a fresh clone; the test accepts its absence rather than fabricating it.

---

## 10. How to reproduce this report

```bash
python -m pip install -r requirements.txt
python -m compileall -q config.py app.py src tests
python -m pytest -q --durations=10
python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=900 Final_Project.ipynb
streamlit run app.py
```

Expected: `compileall` exit 0; `85 passed`; nbconvert exit 0 with 0 error outputs; the app
opens with the five navigation sections.
