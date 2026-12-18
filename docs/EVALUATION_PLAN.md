# Evaluation plan

No metrics have been computed. This file lists what a later evaluation should report.

## Classification

- Accuracy
- Precision, recall, and F1 for the positive (converted) class
- Confusion matrix
- ROC-AUC when predicted scores exist
- A short note on class balance

## Prioritization

- How many true conversions fall in the top 10% and top 20% of ranked leads
- Comparison against contacting leads at random or by a current business rule
- A brief comment on the score threshold stored in `config.py`

## Explainability

- Global view of the features that most affect the score
- One or two individual lead examples, written after the model exists

## What not to claim yet

Do not paste scores, plots, or feature rankings into the repository until the corresponding notebook has been executed in the implementation phase.
