# Dataset notes

The dataset is **not** in this repository and must not be downloaded as part of the template setup.

## Intended table

A later phase should use one lead-level marketing table with a binary conversion label. A suitable public source can be selected then. One candidate to review, without downloading it now, is the UCI Bank Marketing dataset. Another candidate is a digital-ad or CRM lead export with a known conversion flag. The team should record the final choice here before any file is added locally.

## Expected fields to confirm later

| Placeholder | Role |
| --- | --- |
| `lead_id` | Row identifier. Not a predictor. |
| Campaign and channel fields | How the lead was reached. |
| Audience fields | Demographics or firmographics available at contact time. |
| History fields | Previous contacts, responses, or site activity. |
| `converted` | Binary target. Rename this in `config.py` if the source uses another name. |

These names are planning labels, not a claim that a file with this schema has been loaded.

## Storage rules

- Place the untouched source file in `data/raw/` during implementation.
- Place generated tables in `data/processed/`.
- Do not commit raw data, processed extracts, or exports. `.gitignore` already blocks common data extensions.
- Record the download date, source URL, and license in this file when the dataset is actually obtained.

## Target definition to write later

TODO: State what event counts as a conversion, which rows are eligible, and which columns would leak information because they are known only after the outcome.
