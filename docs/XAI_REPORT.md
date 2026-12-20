# Explainability (XAI) Report

**Method:** SHAP (SHapley Additive exPlanations) on the **encoded feature matrix** the
estimator actually sees.
**Model explained:** the shipped `HistGradientBoostingClassifier` pipeline
(`fe → pre → model`).
**Reproduce:** `python -m src.explainability` → writes to `outputs/reports/` and
`outputs/figures/`. Interactive: the **Explainability** tab of `streamlit run app.py`.

> **Read this first.** The model uses `class_weight="balanced"`, so SHAP explains a
> re-weighted **ranking score**, not a calibrated probability. Attributions are
> **associational**, not causal: they say which inputs pushed a score up or down, not what
> would happen if the bank changed a client's age or job.

---

## 1. How the explanations are computed

| Step | Implementation (`Member_03_Evaluation_Deployment/explainability.py`, reused read-only) |
|---|---|
| Input | raw client rows → `fe` (stateless feature engineering) → `pre` (imputation, one-hot encoding, scaling) → 57 numeric columns |
| Background | 100 randomly sampled **training** rows (`default_rng(42)`), encoded by the pipeline |
| Explainer | `shap.TreeExplainer(estimator, background)` on the fitted HistGradientBoosting estimator |
| Fallback | `LinearExplainer` → model-agnostic `Permutation` explainer if the tree explainer cannot be built |
| Global sample | 400 random **training** rows (`default_rng(11)`) |
| Global importance | mean of \|SHAP value\| per encoded feature |
| Local explanation | SHAP values for one client, sorted by absolute magnitude, top 12 |
| Positive class | SHAP values for class 1 ("yes"); 3-D outputs are sliced to the positive class |

**No test data is used to fit the explainer.** The background comes from the training split;
the global sample comes from the training split. The test split is only used for the two
illustrative local examples in §4.

**Additivity note.** `HistGradientBoosting` in scikit-learn can fail SHAP's strict
additivity check, so the member module calls `shap_values(..., check_additivity=False)`.
The attributions remain useful for ranking features and explaining direction; exact
additive reconstruction of the raw model output is not guaranteed. This is inherited from
Member 03 and documented there.

**Artifacts produced** (`outputs/`):

| File | Content |
|---|---|
| `reports/global_feature_importance.csv` | mean \|SHAP\| for all 57 encoded features |
| `reports/shap_artifacts.joblib` | background matrix, feature names, explainer kind (`tree`), base value |
| `reports/explainability_report.md` | auto-generated summary |
| `reports/local_explanation_true_subscriber_high_score.csv` | contributions for the highest-scoring actual subscriber (test row 92) |
| `reports/local_explanation_high_score_non_subscriber.csv` | contributions for the highest-scoring actual non-subscriber (test row 8553) |
| `figures/global_feature_importance.png` | top-15 bar chart |
| `figures/shap_summary_beeswarm.png` | SHAP beeswarm (direction + magnitude) |
| `figures/shap_waterfall_true_positive.png` | waterfall for test row 92 |
| `figures/shap_waterfall_false_positive.png` | waterfall for test row 8553 |

---

## 2. Global feature importance

Top 15 encoded features by mean |SHAP| (computed on 400 training clients):

| Rank | Encoded feature | Original column | Mean \|SHAP\| | What it represents |
|---:|---|---|---:|---|
| 1 | `contact_unknown` | `contact` | **0.2644** | contact channel not recorded |
| 2 | `previous_success` | `poutcome` | **0.2141** | previous campaign ended in success |
| 3 | `has_any_loan` | `housing`/`loan` | **0.1803** | client has a housing or personal loan |
| 4 | `contact_cellular` | `contact` | 0.1676 | reached by mobile phone |
| 5 | `balance` | `balance` | 0.1427 | account balance (signed log) |
| 6 | `month_may` | `month` | 0.1199 | contacted in May |
| 7 | `day` | `day` | 0.1185 | day of month |
| 8 | `age` | `age` | 0.1112 | client age |
| 9 | `marital_married` | `marital` | 0.1015 | married |
| 10 | `month_aug` | `month` | 0.0767 | contacted in August |
| 11 | `month_jun` | `month` | 0.0690 | contacted in June |
| 12 | `month_jul` | `month` | 0.0550 | contacted in July |
| 13 | `pdays` | `pdays` | 0.0427 | days since last contact (NaN → median) |
| 14 | `education_tertiary` | `education` | 0.0353 | tertiary education |
| 15 | `month_jan` | `month` | 0.0301 | contacted in January |

### What the ranking says

1. **Channel and campaign history dominate.** The top four features are all about *how* and
   *when* the client was previously reached, not who they are. `contact_unknown` +
   `contact_cellular` together contribute more than any demographic variable. This matches
   the data insight that channel `unknown` converts at 4.07 % versus 14.92 % for `cellular`.
2. **A previous success is the strongest positive signal.** `previous_success` is second
   overall and the single largest contributor in both local examples (+1.76 and +1.73
   SHAP). Its base rate (64.73 %) is 7.1× the average.
3. **Financial capacity matters.** `has_any_loan` (3rd) and `balance` (5th) capture
   disposable income: clients with no loan convert at 18.22 %, clients with both loans at
   6.07 %.
4. **Seasonality is real and large.** Four `month_*` columns appear in the top 15; May alone
   is the 6th most important feature, consistent with May being the worst-converting month
   (6.72 %) and the highest-volume month.
5. **Demographics are secondary but not negligible.** `age` (8th) captures the non-linear
   U-shape (60+ converts at 33.63 %); `marital_married` (9th) is a modest signal.
6. **The engineered features earn their place.** `previous_success` (rank 2),
   `has_any_loan` (rank 3) and `pdays` (rank 13) are all produced by
   `m02_pipeline.engineer_features`; the one-hot encoded raw columns alone would not expose
   them.

**Leakage check on the XAI side.** Neither `duration` nor `campaign` appears among the 57
encoded features (asserted in `tests/test_preprocessing.py`). The explanation therefore
describes exactly the pre-call information the model is allowed to use.

---

## 3. Direction and magnitude (beeswarm)

`outputs/figures/shap_summary_beeswarm.png` plots one dot per client and feature, coloured
by feature value. Conditional means on the 400-client global sample confirm the direction:

| Feature | Condition | Mean SHAP | Reading |
|---|---|---:|---|
| `contact_unknown` | channel = unknown (n=129) | **−0.473** | not knowing the channel pushes the score down |
| | channel known (n=271) | +0.165 | |
| `previous_success` | previous outcome = success (n=19) | **+2.018** | a past success is a large positive push |
| | otherwise (n=381) | −0.124 | |
| `has_any_loan` | has a loan (n=262) | −0.117 | loans push the score down |
| | no loan (n=138) | +0.301 | |
| `balance` | balance > 0 (n=339) | +0.042 | positive balance pushes up |
| | balance ≤ 0 (n=61) | −0.298 | overdrawn pushes down |
| `month_may` | contacted in May (n=128) | −0.201 | May pushes down |
| | other months (n=272) | +0.082 | |
| `age` | < 30 (n=46) | +0.193 | non-monotone: young and old pushed up, middle aged pushed down |
| | 30–44 (n=228) | −0.056 | |
| | 45–59 (n=114) | −0.124 | |
| | 60+ (n=12) | +0.635 | |

August is also negative (`month_aug`, n=46, mean −0.403). The rare high-conversion months
(October, March, September) have positive means (+0.55 to +0.87) but only 3–5 clients each
in the 400-row sample, so their attributions are noisy.

---

## 4. Local explanations (two real test clients)

### 4.1 A subscriber the model found — test row 92 (score 0.953, actual `yes`)

| Rank | Encoded feature | Encoded value | SHAP | Direction |
|---:|---|---:|---:|---|
| 1 | `previous_success` | 1 | **+1.760** | strong push up |
| 2 | `pdays` | 92 | +0.493 | contacted 92 days ago → push up |
| 3 | `month_oct` | 1 | +0.306 | October campaign → push up |
| 4 | `has_any_loan` | 0 | +0.204 | no loan → push up |
| 5 | `contact_unknown` | 0 | +0.147 | channel known → push up |
| 6 | `month_may` | 0 | +0.098 | not May → push up |
| 7 | `contact_cellular` | 1 | +0.097 | cellular channel → push up |
| 8 | `balance` | 7.16 (log) | +0.078 | positive balance → push up |

**Plain language:** this client is a past success from an October campaign, reached by
cellular phone, with no loans and a positive balance. Every top driver points the same way,
so the score is high (0.953). This matches the business intuition in `DATA_INSIGHTS.md`.

### 4.2 A false positive — test row 8553 (score 0.952, actual `no`)

| Rank | Encoded feature | Encoded value | SHAP | Direction |
|---:|---|---:|---:|---|
| 1 | `previous_success` | 1 | **+1.730** | strong push up |
| 2 | `pdays` | 92 | +0.454 | push up |
| 3 | `age` | 69 | +0.388 | older client → push up |
| 4 | `has_any_loan` | 0 | +0.229 | no loan → push up |
| 5 | `contact_unknown` | 0 | +0.136 | channel known → push up |
| 6 | `balance` | 8.43 (log) | +0.132 | positive balance → push up |
| 7 | `contact_cellular` | 1 | +0.091 | push up |
| 8 | `month_jan` | 1 | −0.088 | January → push down |

**Plain language:** this client looks almost identical to the subscriber above — a past
success, no loans, reached by cellular phone, and older — so the model gives a 0.952 score.
The client declined anyway. This is the irreducible uncertainty of the problem: even in the
`poutcome = success` group, where the model's recall is 100 %, precision is only 65 %
(107 false positives among 306 clients). The explanation shows *why the model was
reasonable* — it does not mean the model was wrong to flag the client.

### 4.3 Bug fixed during the rebuild

Member 03's `explain_local` chose the "false-positive" example as the highest-scoring client
overall (`argmax(score)`). Because the highest-scoring test client (row 92) is a genuine
subscriber, **both saved waterfalls showed the same client**. Member 03 is read-only, so the
fix lives in `src/explainability.py::explain_local_examples`, which selects the
highest-scoring client with `y == 0` and `score >= 0.50` (row 8553, score 0.952). A test
(`test_saved_local_examples_are_distinct_and_correct`) now guards this.

### 4.4 Live per-client explanations

The Streamlit **Client Input & Prediction** tab calls `src.explainability.local_explanation`
for the client just scored and shows the top-10 SHAP contributions as a table, a bar chart
and three plain-language sentences. This works for any client, not just the two saved
examples.

---

## 5. What the explanations should and should not be used for

**Appropriate uses**

- Sanity-checking that the model relies on plausible pre-call drivers (channel, previous
  outcome, loans, balance, month, age) — it does.
- Giving a campaign agent a short reason why a client is ranked high ("previous campaign
  succeeded; no loans; reached by cellular phone").
- Spotting data-quality issues: the dominance of `contact_unknown` signals that missing
  channel records are a major source of lost conversions.
- Debugging model changes: a new model that suddenly relies on `day` or `marital` more than
  campaign history deserves scrutiny.

**Inappropriate uses**

- **Quoting the score as a probability.** It is not calibrated (see `MODEL_EVALUATION.md`
  §6: a 0.93 score corresponds to ~70 % observed subscription). SHAP values are in the
  model's log-odds units of the weighted score.
- **Causal claims.** "Raising `balance` would increase conversion" does not follow from a
  positive SHAP value; balance is correlated with income and client segment.
- **Individual fairness decisions.** SHAP explains the score, not whether using `age`,
  `marital` or `job` is ethically acceptable (see `MODEL_CARD.md`).
- **Reading one-hot columns as standalone effects.** `month_may = 0` is only meaningful
  relative to the reference month (April is the dropped level); its SHAP value is a
  deviation from the base value, not an absolute effect.
- **Treating `check_additivity=False` attributions as exact decompositions.** They are
  reliable for ranking and direction, not for exact arithmetic reconstruction.

---

## 6. Limitations and biases in the explanation

| Limitation | Consequence |
|---|---|
| SHAP explains the *encoded* matrix, not raw columns | a categorical feature is split across several one-hot columns; the app groups nothing, so users see `contact_cellular` and `contact_unknown` separately |
| Correlated features share credit | `poutcome = success` and `previous_success` (and `pdays`) overlap; attribution among them is not unique |
| Background = 100 training rows | a small background adds sampling noise to TreeExplainer; the global ranking is stable, individual SHAP values are approximate |
| TreeExplainer with `check_additivity=False` | direction and ranking are trustworthy; exact sum-to-output is not guaranteed |
| Global sample = 400 training rows | standard errors on mean \|SHAP\| are not shown; small gaps between adjacent ranks (e.g. rank 6–8) are not meaningful |
| Explanations are for the weighted score | they describe what drives the ranking, not the literal subscription probability |
| Associational only | month and channel effects partly reflect campaign strategy, not client intent |
