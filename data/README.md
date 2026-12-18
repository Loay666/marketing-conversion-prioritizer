# Data

`raw/` is reserved for the untouched UCI file. `processed/` is reserved for tables produced later. Both folders are empty. Do not commit `bank-full.csv` or any extract. `.gitignore` blocks common table and model extensions.

## Dataset

| Item | Value |
| --- | --- |
| Collection | UCI Bank Marketing |
| File | `bank-full.csv` |
| Citation | S. Moro, P. Rita, and P. Cortez, Bank Marketing, UCI Machine Learning Repository |
| Source page | https://archive.ics.uci.edu/dataset/222/bank+marketing |
| Included in this repository | No |

UCI describes `bank-full.csv` as the full, date-ordered campaign table: one row per client contact, with client attributes, the current campaign contact, previous-campaign history, and the outcome. The publisher reports 45,211 rows and 17 columns. That count is the archive description, not a measurement from this project.

## Target

`y` is the binary label. `yes` means the client subscribed a term deposit. `no` means the client did not. The operational goal is to rank clients before contact, not only to print a yes/no label.

## Columns

Client:

| Column | Role |
| --- | --- |
| `age` | Numeric age |
| `job` | Categorical job. Includes the level `unknown` |
| `marital` | `married`, `divorced`, or `single`. UCI notes that `divorced` also covers widowed |
| `education` | `unknown`, `secondary`, `primary`, or `tertiary` |
| `default` | Has credit in default? `yes` or `no` |
| `balance` | Average yearly balance in euros |
| `housing` | Has a housing loan? `yes` or `no` |
| `loan` | Has a personal loan? `yes` or `no` |

Current campaign contact:

| Column | Role |
| --- | --- |
| `contact` | `unknown`, `telephone`, or `cellular` |
| `day` | Day of month of the last contact |
| `month` | Month of the last contact |
| `duration` | Last contact length in seconds. Exclude from pre-contact features |

History:

| Column | Role |
| --- | --- |
| `campaign` | Contacts during this campaign, including the last contact |
| `pdays` | Days since the previous campaign contact |
| `previous` | Contacts before this campaign |
| `poutcome` | Previous campaign outcome: `unknown`, `other`, `failure`, or `success` |

## `duration` and target leakage

`duration` is measured after the phone call ends. Longer calls are strongly tied to subscription, but a prioritizer that runs before the call cannot know the duration. Using it would leak the outcome into the features and overstate how well the model can choose whom to dial. Member 02 must leave `duration` out of the pre-contact feature set. It may be mentioned only as a leakage warning.

## `pdays = -1`

In `bank-full.csv`, `pdays = -1` is a sentinel, not a negative waiting time. It means the client was not contacted in a previous campaign. `previous` is then typically 0. Later code must not average `-1` with real day counts. A later binary flag such as "contacted before" can be derived from `pdays != -1`. The older UCI extract used `999` for the same idea. This project uses the `bank-full.csv` encoding, so the sentinel is `-1`.

## Categorical `unknown`

`unknown` is an explicit category, not an empty CSV cell. It appears on:

- `job`
- `education`
- `contact`
- `poutcome`

Member 01 should document how each `unknown` level will be kept, grouped, or encoded. Do not drop those rows in the template, and do not treat `unknown` as a numeric missing value.

## Local storage rules

1. Obtain `bank-full.csv` outside this template step.
2. Store it only at `data/raw/bank-full.csv` on a local machine.
3. Record the download date beside this file when that happens.
4. Write derived tables under `data/processed/` and keep them out of Git.
