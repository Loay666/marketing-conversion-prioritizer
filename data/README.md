# Data

## Source

**UCI Machine Learning Repository — Bank Marketing** (dataset ID 222)
<https://archive.ics.uci.edu/dataset/222/bank+marketing>

Citation: S. Moro, P. Cortez and P. Rita. *A Data-Driven Approach to Predict the Success of
Bank Telemarketing.* Decision Support Systems, 62:22-31, 2014.

Licence: CC BY 4.0 (UCI Machine Learning Repository).

## Files

| Path | Committed? | Description |
|---|---|---|
| `Member_01_Data_EDA/bank_marketing_cleaned.xlsx` | yes | Cleaned dataset produced by Member 01 — **the single modelling input** (45,211 × 18). |
| `data/bank-full.csv` | no (git-ignored) | Raw UCI export (45,211 × 17, `;`-separated). Optional: only used for the raw-vs-cleaned quality comparison. |
| `data/bank-names.txt` | no (git-ignored) | Raw attribute description from the UCI archive. |

## Getting the raw file (optional)

```bash
# from the repository root
curl -L -o data/raw/bank-marketing.zip "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
unzip -o data/raw/bank-marketing.zip bank.zip -d data/raw
unzip -o data/raw/bank.zip bank-full.csv bank-names.txt -d data/
```

(`bank-marketing.zip` contains `bank.zip`, which contains `bank-full.csv` and
`bank-names.txt`.)

If the raw file is missing, the project still runs: `src.data_loader` reads Member 01's
cleaned file and `quality_report()` simply omits the "raw" row instead of inventing numbers.

## Schema of the cleaned file

| Column | Type | Notes |
|---|---|---|
| `age` | numeric | 18–95 |
| `job` | categorical | 12 levels, `unknown` = 288 |
| `marital` | categorical | divorced / married / single |
| `education` | categorical | primary / secondary / tertiary / unknown (1,857) |
| `default` | categorical | no / yes / unknown |
| `balance` | numeric | −8,019 to 102,127; heavy right tail |
| `housing` | categorical | no / yes |
| `loan` | categorical | no / yes |
| `contact` | categorical | cellular / telephone / unknown (13,020) |
| `day` | numeric | 1–31, day of the last contact |
| `month` | categorical | jan … dec |
| `duration` | numeric | **excluded** — measured during the call (leakage) |
| `campaign` | numeric | **excluded** — contacts made during this campaign |
| `pdays` | numeric | 0 = never contacted before (36,954 rows); raw UCI uses −1 |
| `previous` | numeric | contacts before this campaign |
| `poutcome` | categorical | success / failure / other / unknown (36,959) |
| `previously_contacted` | numeric | derived by Member 01; **excluded** — re-derived inside the pipeline as `was_contacted_before` |
| `y` | target | `yes` (5,289 / 11.70 %) / `no` (39,922 / 88.30 %) |

`unknown` is a recorded category in the original data, not a missing value; the dataset has
0 missing cells and 0 duplicate rows.

## Leakage warning

`duration` is the call length and is only known **after** the call. Using it produces a
ROC-AUC above 0.9 offline and a useless model in production. It is excluded everywhere:
in the pipeline, in the schema, in the SHAP input and in the app. `campaign` is excluded
as well because Member 01's input form does not collect it.
