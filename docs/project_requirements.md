# Project requirements

## Problem

A bank runs a phone campaign for term-deposit subscriptions. Agents cannot call every client with the same effort. The system should estimate who is more likely to subscribe and order the contact list before any call is placed.

## Learning task

Binary classification of `y` on UCI `bank-full.csv`, followed by ranking. Positive class: `yes`.

This document is the requirement. No model has been trained and the CSV is not in the repository.

## Functional requirements for a later build

1. Load the local `bank-full.csv` through Member 01's loader.
2. Describe schema, `unknown` levels, and `pdays = -1` before changing rows.
3. Clean data with written rules and keep a copy of the raw file.
4. Build a pre-contact feature table that excludes `duration`.
5. Fit preprocessing on training rows only.
6. Train a simple baseline, then compare additional classifiers.
7. Validate with a stratified scheme and tune only after the baseline is recorded.
8. Evaluate with accuracy, precision, recall, F1, a confusion matrix, and ROC-AUC, plus a top-decile view of captured subscriptions.
9. Inspect errors and probability reliability before trusting a threshold.
10. Explain scores with SHAP after a model exists.
11. Show an input check screen and a results screen. Do not train inside the application.
12. Prepare a local run path. Deployment to a server is a later decision, not part of the template.

## Data rules that are already fixed

- Dataset file name: `bank-full.csv`.
- Target column: `y`.
- Positive label: `yes`.
- Exclude `duration` because it leaks the target for pre-contact prediction.
- `pdays = -1` means the client was not previously contacted.
- `unknown` on `job`, `education`, `contact`, and `poutcome` is a real category that needs an explicit policy.

## Out of scope for the template

Downloading the file, exploratory plots, cleaning code, feature code, estimators, predictions, SHAP values, a working Streamlit app, and deployment.

## Acceptance for this delivery

- The directory layout matches the member split.
- Python modules contain descriptions and TODOs only.
- Notebooks are valid, markdown-only, and have no saved results.
- Documentation states the Bank Marketing contract above.
- Git history of the original template commit is still reachable.
