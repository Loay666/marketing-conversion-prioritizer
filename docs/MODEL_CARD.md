# Model Card — Bank Marketing Conversion Prioritizer

Following the structure of Mitchell et al., *Model Cards for Model Reporting* (2019).

---

## 1. Model details

| Item | Value |
|---|---|
| Model type | Binary classifier — `HistGradientBoostingClassifier` inside a scikit-learn `Pipeline` |
| Version | 1.0 (rebuilt 2026-12-20, root `models/best_model.joblib`, 193 KB) |
| Pipeline | `fe` (`m02_pipeline.engineer_features`, stateless) → `pre` (median/mode imputation, one-hot encoding, no scaling) → `model` |
| Hyper-parameters | `learning_rate=0.02918`, `max_iter=300`, `max_leaf_nodes=31`, `min_samples_leaf=50`, `l2_regularization=0.28016`, `class_weight="balanced"`, `random_state=42` |
| Input | 14 raw client columns known **before** the call: `age`, `job`, `marital`, `education`, `default`, `balance`, `housing`, `loan`, `contact`, `day`, `month`, `pdays`, `previous`, `poutcome` |
| Output | A continuous **ranking score** in [0, 1] (not a calibrated probability), a thresholded label, and a priority band (Low / Medium / High) |
| Decision threshold | Default 0.50 (verified baseline); train-OOF F1-optimal 0.62 (saved in `models/operating_point.json`) |
| Training data | 36,168 rows from `Member_01_Data_EDA/bank_marketing_cleaned.xlsx` (UCI Bank Marketing, 45,211 clients, stratified 80/20 split, seed 42) |
| Selection | 5-fold stratified CV on the training split only; highest ROC-AUC (PR-AUC tie-break) among Logistic Regression, Random Forest and HistGradientBoosting |
| Artifacts | `models/best_model.joblib`, `models/input_schema.json`, `models/model_info.json`, `models/operating_point.json` |
| Licence of data | CC BY 4.0 (UCI Machine Learning Repository) |

---

## 2. Intended use

**Primary use.** Rank clients of a retail bank's term-deposit campaign by their likelihood
of subscribing, so the campaign team contacts the most promising clients first when call
capacity is limited.

**Intended users.** Campaign analysts and marketing operations staff, through the Streamlit
application (`streamlit run app.py`) or the Python API (`src.predict`).

**Out of scope / not intended for**

- Quoting subscription probabilities. The scores are shifted by `class_weight="balanced"`
  and are **not calibrated** (a score of 0.93 corresponds to ~70 % observed subscription).
- Deciding creditworthiness, pricing, or any decision other than marketing contact order.
- Clients from other banks, other countries, other product lines, or periods far from
  2008–2010 without re-validation.
- Individual-level decisions without human review — the model prioritises, a human decides.
- Automated contact without consent / without respecting do-not-contact rules.

---

## 3. Factors and features

| Feature group | Columns | Why it matters (evidence) |
|---|---|---|
| Previous campaign outcome | `poutcome` → `previous_success` | `success` converts at 64.73 % vs 9.16 % for unknown (7.1×); 2nd most important SHAP feature |
| Contact channel | `contact` | `cellular` 14.92 % vs `unknown` 4.07 %; `contact_unknown` is the #1 SHAP feature |
| Financial capacity | `balance`, `housing`, `loan` → `has_any_loan`, `has_negative_balance` | no loans → 18.22 % vs both loans → 6.07 %; `has_any_loan` is #3 SHAP feature |
| Recency of contact | `pdays`, `previous` → `was_contacted_before` | 36,954 clients were never contacted before; `pdays` recoded so "never" is missing → median-imputed inside the pipeline |
| Campaign timing | `month`, `day` | May (13,766 calls) converts at 6.72 %; March at 51.99 % (477 clients) |
| Demographics | `age`, `job`, `marital`, `education`, `default` | 60+ converts at 33.63 % vs 45–59 at 9.40 %; students 28.68 % vs blue-collar 7.27 % |

**Excluded by design (leakage / availability):** `duration` (measured during the call),
`campaign` (contacts made during the current campaign; not on the input form),
`previously_contacted` (re-derived as `was_contacted_before`), and the target `y`.

**Unknown values** (`job` 288, `education` 1,857, `contact` 13,020, `poutcome` 36,959) are
recorded categories in the source data, encoded as their own level, not imputed.

---

## 4. Metrics

### 4.1 Final test-set metrics — untouched split, n = 9,043, threshold 0.50

| Metric | Value |
|---|---:|
| Accuracy | 0.8252 |
| Precision (yes) | 0.3580 |
| Recall (yes) | 0.6229 |
| F1 (yes) | 0.4546 |
| ROC-AUC | 0.8014 |
| PR-AUC | 0.4575 |
| Specificity | 0.8520 |
| Confusion matrix | TN 6,803 · FP 1,182 · FN 399 · TP 659 |
| Base rate (positive class) | 11.70 % |

### 4.2 At the train-OOF-selected threshold 0.62 (same model, same split)

| Metric | Value |
|---|---:|
| Accuracy | 0.8708 |
| Precision (yes) | 0.4563 |
| Recall (yes) | 0.5425 |
| F1 (yes) | 0.4957 |
| Specificity | 0.9143 |
| Confusion matrix | TN 7,301 · FP 684 · FN 484 · TP 574 |

Trade-off: +4.6 accuracy points, +4.1 F1 points, −42 % wasted calls, at the cost of
85 more missed subscribers (recall −8.0 points). The threshold was chosen on **training
out-of-fold** scores only.

### 4.3 Cross-validation (training split, 5-fold, seed 42)

| Algorithm | Tuned ROC-AUC | Tuned PR-AUC | Tuned F1 @0.50 |
|---|---:|---:|---:|
| Logistic Regression | 0.7682 | 0.4016 | 0.3853 |
| Random Forest | 0.7884 | 0.4321 | 0.4468 |
| **HistGradientBoosting (selected)** | **0.7955** | **0.4453** | **0.4472** |

Full comparison, runtimes and the headroom analysis: `docs/MODEL_EVALUATION.md`.

### 4.4 Subgroup behaviour (test set, threshold 0.50)

| Group | Recall | Precision | Note |
|---|---:|---:|---|
| `poutcome = success` | 1.000 | 0.650 | all 199 subscribers found; 107 false positives |
| `poutcome = unknown` | 0.495 | 0.293 | 332 of 399 false negatives come from this group |
| `contact = cellular` | 0.676 | 0.362 | |
| `contact = telephone` | 0.821 | 0.327 | small group (67 positives) |
| `contact = unknown` | 0.039 | 0.286 | effectively not prioritised |
| age 60+ | 0.946 | 0.400 | |
| age 30–44 | 0.539 | 0.336 | largest group |
| `job = blue-collar` | 0.431 | 0.371 | most subscribers missed |
| `job = student` | 0.860 | 0.381 | low support (50 positives) |

---

## 5. Evaluation and validation

- **Protocol:** one stratified 80/20 split (seed 42) shared with Members 02 and 03; the test
  split is used once for reporting, never for tuning, selection or threshold choice.
- **Baseline reproduction:** the root pipeline reproduces the committed Member 03 test
  metrics bit-for-bit at threshold 0.50 (`tests/test_models.py`).
- **Cross-validation:** 5-fold stratified on the training split, identical folds for all
  candidates; default vs tuned reported separately.
- **Threshold study:** F1-maximising grid search on train out-of-fold predictions; test set
  used only to report the outcome.
- **Explainability:** SHAP (TreeExplainer) on the encoded matrix; global ranking and local
  explanations in `docs/XAI_REPORT.md`.
- **Reliability:** train-OOF Brier score 0.1578; reliability curve shows scores overstate
  absolute probability (monotone, useful for ranking only).
- **Test suite:** 80+ automated tests covering data, leakage, preprocessing, models,
  predictions, the Streamlit app and notebook execution — see `docs/TEST_REPORT.md`.

---

## 6. Ethical considerations and fairness

| Concern | Assessment | Mitigation / recommendation |
|---|---|---|
| **Socio-economic proxies** | `job`, `education`, `balance`, `marital` and `age` correlate with income and social status. The model will contact higher-income / older / student clients more often. | Documented; review contact lists for systematic exclusion of protected or vulnerable groups. Do not use the score for anything other than contact ordering. |
| **Age** | `age` is a protected attribute in many jurisdictions; 60+ clients are heavily prioritised (recall 0.946) and 45–59 under-prioritised (0.544). | Fairness audit by age group before deployment; consider a model without `age` if regulation requires. |
| **Disparate recall** | Blue-collar workers (recall 0.431) and clients with an unrecorded channel (0.039) are much less likely to be flagged. | Do not interpret a low score as "this client will not subscribe"; clients scored 0.25–0.50 still subscribe at 6.87 %. |
| **Feedback loops** | The model is trained on past campaign decisions (who was called, when, by which channel). It reproduces the bank's historical targeting. | A/B test the prioritised list against the current process before full rollout; retrain periodically with new data. |
| **Over-contacting** | At threshold 0.50 the model flags 1,841 clients (20 % of the test set) for contact, 1,182 of whom decline. | Use the 0.62 operating point or a call-capacity budget to limit contacts; respect consent and frequency limits. |
| **Privacy** | Inputs are non-identifying campaign attributes, but `balance`, `age`, `job` are personal financial data. | No client identifiers are stored by the app; uploaded CSVs are processed in memory only. |
| **Explainability** | SHAP explains the score but is associational. | Show plain-language reasons, never present them as causal advice. |

---

## 7. Limitations

- **Ceiling without `duration`:** ROC-AUC ≈ 0.80 is the practical maximum for pre-call
  features; LightGBM, CatBoost, blends and extra feature engineering did not improve it
  beyond +0.002 (inside noise). Adding `duration` would jump above 0.9 but is leakage.
- **Class weighting:** scores are not calibrated; do not interpret them as probabilities.
- **Temporal drift:** data is from one Portuguese bank, 2008–2010; the split is random, not
  chronological. Performance on later periods is unknown.
- **`unknown` channel:** 13,020 clients have no recorded channel; the model barely ranks
  them (recall 0.039). Fix the data-capture process rather than the model.
- **Rare groups:** several subgroups have fewer than 100 subscribers; their recall and
  precision estimates are unstable.
- **Threshold 0.62** was selected on train OOF scores; it is a recommendation, not a
  guarantee. Re-validate on a fresh period before adopting it.
- **Not a causal model:** it does not estimate the effect of contacting a client.

---

## 8. Maintenance and contact

- **Retrain** when the campaign process, product or client population changes, or at least
  every 6–12 months: `python -m src.train && python -m src.evaluate && python -m src.explainability`.
- **Monitor** score distribution drift, positive rate, calibration and subgroup recall.
- **Re-run the test suite** after any change: `python -m pytest -q`.
- **Reproducibility:** fixed seeds (42), pinned dependency ranges in `requirements.txt`,
  all artifacts regenerated by `Final_Project.ipynb`.
