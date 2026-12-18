# Methodology plan

This document describes the intended method. It is not an analysis write-up, because no data has been studied and no model has been fit.

## Question

Which leads should the marketing team contact first if the aim is to increase conversions from a limited outreach budget?

## Task type

Supervised binary classification, followed by ranking. The positive class is a converted lead. The operational output is an ordered contact list, not only a yes/no label.

## Planned validation

TODO: Choose a stratified hold-out or cross-validation scheme and record it before training.

Rules for the later implementation:

- Keep a final test set untouched until the model choice is fixed.
- Fit encoders and scalers inside the training split only.
- Compare at least one simple baseline with the selected models.
- Report precision, recall, F1, and ROC-AUC in addition to accuracy if the classes are uneven.
- For prioritization, also plan a gains or lift view of the top contact deciles.

## Models to consider later

The team may research logistic regression, a tree ensemble, and one additional classifier. Model choice, hyperparameters, and results belong in a later revision of this file and in `notebooks/05_modeling.ipynb`.

## Explainability

TODO: Use SHAP or another documented method to describe which features push a lead up or down the priority list. No explanation artifacts are included in the template.

## Ethics and use

The priority list is a decision-support tool. A later report should state who is scored, which attributes are allowed, and that a score is not a reason to hide an offer from a protected group without review.
