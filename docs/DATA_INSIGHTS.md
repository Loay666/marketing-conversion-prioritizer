# Data Insights Report

All numbers in this document are computed from the committed dataset
(`Member_01_Data_EDA/bank_marketing_cleaned.xlsx`) by `src/data_loader.py`
(`quality_report()`, `leakage_audit()`, `insights()`). Nothing here is estimated or copied
from a slide.

---

## 1. Problem definition

A retail bank runs outbound phone campaigns to sell **term deposits**. Contacting every
client is expensive and most calls do not convert. The task is therefore:

> **Given only information known before the call, rank clients by how likely they are to
> subscribe, so the campaign team contacts the most promising clients first.**

- **Task type:** binary classification (subscribe: `yes` / `no`) with a ranking use-case.
- **Positive class:** `y == "yes"` (11.70 % of clients).
- **Primary ranking metric:** ROC-AUC (threshold-free ordering quality); PR-AUC as a
  secondary metric because the positive class is rare.
- **Operating metric:** precision / recall / F1 at an explicit, pre-registered decision
  threshold.
- **Unit of analysis:** one client / one campaign contact record.

---

## 2. Data source

| Item | Value |
|---|---|
| Dataset | UCI Machine Learning Repository — Bank Marketing (ID 222) |
| Citation | S. Moro, P. Cortez, P. Rita, *Decision Support Systems* 62:22–31, 2014 |
| Licence | CC BY 4.0 |
| Raw file | `data/bank-full.csv` — 45,211 rows × 17 columns, `;`-separated (not committed) |
| Modelling input | `Member_01_Data_EDA/bank_marketing_cleaned.xlsx` — 45,211 × 18 |
| Period | May 2008 – November 2010 (Portuguese retail bank) |

The raw file is not committed to keep the repository light; `data/README.md` explains how
to obtain it. The cleaned file produced by Member 01 **is** committed and is the only file
the pipeline needs.

---

## 3. Data dictionary

| Column | Role | Type | Range / levels |
|---|---|---|---|
| `age` | feature | numeric | 18 – 95 (mean 40.9, median 39) |
| `job` | feature | categorical | 12 levels (`admin.`, `blue-collar`, `entrepreneur`, `housemaid`, `management`, `retired`, `self-employed`, `services`, `student`, `technician`, `unemployed`, `unknown`) |
| `marital` | feature | categorical | divorced, married, single |
| `education` | feature | categorical | primary, secondary, tertiary, unknown |
| `default` | feature | categorical | no, yes, unknown |
| `balance` | feature | numeric | −8,019 – 102,127 (mean 1,362, median 448) |
| `housing` | feature | categorical | no, yes |
| `loan` | feature | categorical | no, yes |
| `contact` | feature | categorical | cellular, telephone, unknown |
| `day` | feature | numeric | 1 – 31 |
| `month` | feature | categorical | jan … dec |
| `duration` | **excluded** | numeric | call length — known only after the call |
| `campaign` | **excluded** | numeric | contacts during this campaign — not collected by the input form |
| `pdays` | feature | numeric | 0 = never contacted (36,954 rows); otherwise 1 – 871 |
| `previous` | feature | numeric | 0 – 275 |
| `poutcome` | feature | categorical | failure, other, success, unknown |
| `previously_contacted` | **excluded** | numeric | Member 01's derived column; re-derived in the pipeline |
| `y` | **target** | binary | yes = 5,289 (11.70 %), no = 39,922 (88.30 %) |

---

## 4. Cleaning — before vs after

`data_loader.quality_report()` compares the raw UCI export with Member 01's cleaned file.

| Stage | Rows | Columns | Missing cells | Duplicate rows | `pdays = −1` rows | `unknown` cells | Positive class |
|---|---:|---:|---:|---:|---:|---:|---:|
| raw (UCI) | 45,211 | 17 | 0 | 0 | 36,954 | 52,124 | 5,289 |
| cleaned (Member 01) | 45,211 | 18 | 0 | 0 | 0 | 52,124 | 5,289 |

What Member 01 changed (inspected read-only in `Data_&_EDA_.ipynb`):

1. **Recoded `pdays`**: raw `-1` ("never contacted") → `0`, so `pdays > 0` means "contacted
   before" in both encodings. No rows were dropped.
2. **Added `previously_contacted`** (`pdays > 0`); the pipeline re-derives it as
   `was_contacted_before` and drops the original column.
3. **Kept `unknown` as a category.** These are recorded values ("not recorded at the time"),
   not missing data: `job` 288, `education` 1,857, `contact` 13,020, `poutcome` 36,959.
   Imputing them would invent information; they are encoded as their own level.
4. **No rows removed, no duplicates created**: 45,211 rows before and after; target counts
   unchanged (5,289 / 39,922).

**Verdict:** the cleaned file is a faithful, lossless transformation of the raw data with
one encoding change and one derived column. It is safe to use as the single modelling input.

---

## 5. Data-driven insights

### Insight 1 — The classes are strongly imbalanced; accuracy is a misleading objective

5,289 of 45,211 clients subscribed (**11.70 %**). A dummy model that predicts "no" for
everyone already scores **88.30 % accuracy** while finding zero subscribers. Accuracy alone
therefore rewards doing nothing; model selection must use ranking metrics (ROC-AUC / PR-AUC)
and precision/recall at an explicit threshold. This is why every model in this project uses
`class_weight="balanced"` and why the final report shows precision, recall and F1 next to
accuracy.

### Insight 2 — A successful previous campaign is the strongest behavioural signal

| `poutcome` (previous campaign) | Clients | Subscription rate |
|---|---:|---:|
| success | 1,511 | **64.73 %** |
| other | 1,840 | 16.68 % |
| failure | 4,901 | 12.61 % |
| unknown (no previous campaign recorded) | 36,959 | 9.16 % |

A client whose last campaign ended in `success` is **7.1× more likely** to subscribe than
one with no recorded outcome. The model learns this through the derived `previous_success`
flag (2nd most important feature by mean |SHAP|). **Action:** clients with a past success
belong at the top of any contact list.

### Insight 3 — The contact channel and the calendar month matter as much as the client

- `cellular` converts at **14.92 %** (29,285 clients), `telephone` at 13.42 % (2,906), and
  `unknown` (channel not recorded) at only **4.07 %** (13,020). The `unknown` channel is the
  single most important encoded feature in the model (mean |SHAP| 0.264).
- Best month: **March (51.99 %)** — but only 477 clients, so the estimate is noisy.
  Worst month: **May (6.72 %)** — and May is by far the largest call volume (13,766
  clients). December (46.73 %, 214 clients) and September (46.46 %, 579 clients) are also
  small, high-conversion months.

**Action:** channel availability and campaign timing are levers the business controls.
A model that ignores `month` would miss the largest source of variation in the data.

### Insight 4 — Age is non-linear: the youngest and oldest clients convert most

| Age group | Clients | Subscription rate |
|---|---:|---:|
| 60+ | 1,784 | **33.63 %** |
| <30 | 5,273 | 17.60 % |
| 30–44 | 24,274 | 10.12 % |
| 45–59 | 13,880 | 9.40 % |

The two middle groups hold **84 % of all clients** yet convert below the 11.70 % average,
while clients aged 60+ convert at nearly three times the average. A purely linear age
effect would miss this U-shape; the pipeline adds an ordinal `age_group` feature and the
tree model learns the non-linearity directly. **Action:** older clients and young adults
are under-weighted by a simple "average client" heuristic.

### Insight 5 — Occupation is a strong proxy for disposable income and availability

| Job | Subscription rate |
|---|---:|
| student | **28.68 %** |
| retired | 22.79 % |
| unemployed | 15.50 % |
| management | 13.76 % |
| … | … |
| entrepreneur | 8.27 % |
| blue-collar | **7.27 %** |

A spread of **21.4 percentage points** between students and blue-collar workers. Loans
compound the effect: clients with neither a housing nor a personal loan convert at 18.22 %,
those with both at 6.07 %.

**Action:** job is a legitimate pre-contact feature and is kept, but it correlates with
socio-economic status — a fairness consideration documented in `docs/MODEL_CARD.md`.

---

## 6. Leakage audit

`data_loader.leakage_audit()` classifies every column:

| Column | Role | Reason |
|---|---|---|
| `y` | target | label to predict |
| `duration` | excluded | only known during/after the call |
| `campaign` | excluded | contacts made during the current campaign; not on Member 01's input form |
| `previously_contacted` | excluded | duplicate of a feature re-derived inside the pipeline |
| all other 14 columns | feature | known before the call |

The pipeline enforces this: `src.preprocessing.leakage_guard()` raises `LeakageError` if a
post-call column reaches the feature matrix, and a test verifies that changing `duration`
does not change any prediction.

**Why not use `duration`?** It is the strongest single predictor in the raw data (a model
using it reaches ROC-AUC > 0.9), but it is measured *after* the call. A deployed model that
needs `duration` cannot prioritise clients before calling them. Excluding it is the
difference between a useful project and a leakage demo.

---

## 7. Data limitations

- **Single bank, single country, 2008–2010.** Behaviour may not transfer to other markets or
  to the present day.
- **Temporal drift.** The data is observational and ordered in time; the official split is
  stratified random (to stay comparable with Members 02/03), not chronological. A
  production deployment should validate on a later period.
- **Macro-economic features are absent.** The dataset was collected during the financial
  crisis; no macro variables are included.
- **Self-selection in `month` and `contact`.** Campaign strategy determines who is called
  when and how; those features partly encode the bank's own decisions, not client intent.
- **Small high-conversion months.** March, September, October and December each have fewer
  than 1,000 clients — their rates are unstable.
- **`unknown` is informative.** "Not recorded" correlates strongly with low conversion; a
  missingness pattern is itself a feature, not noise.
