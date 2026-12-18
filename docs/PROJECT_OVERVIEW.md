# Project overview

## Title

Marketing Conversion Prioritizer

## Course context

Machine learning group project template for three members. The current delivery is the project skeleton: folders, documentation, notebooks, and source placeholders.

## Goal

Help a marketing team decide whom to contact first. A later model should estimate the chance that a lead converts. A later ranking step should turn those estimates into a priority list.

## Scope of this delivery

Included:

- Folder structure for data, notebooks, source code, tests, documentation, and a future dashboard
- README files for the project and for each member
- Configuration placeholders
- Empty module and test templates
- Jupyter notebooks that contain section headings and TODOs only

Excluded:

- Dataset files
- Data cleaning and exploratory analysis
- Feature engineering
- Model training and evaluation
- Predictions, explanations, and a working application
- Deployment

## Planned pipeline

The stages below are a plan. None of them are implemented.

1. Describe the lead table and the conversion label.
2. Inspect data quality and class balance.
3. Clean records and encode inputs inside a later training pipeline.
4. Define features that a marketer can explain.
5. Compare a small set of classifiers against a simple baseline.
6. Rank leads by predicted conversion chance.
7. Explain the main drivers for a high-priority lead.
8. Show the ranked list in a local dashboard.

## Success criteria for a future implementation

- The conversion label and split strategy are documented before fitting.
- Preprocessing is fit on training data only.
- Ranking quality is discussed with classification metrics, not accuracy alone.
- The dashboard reads saved outputs and does not retrain on every click.

## Current status

Template only. No experiment has been run.
