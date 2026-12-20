# Final test evaluation (Member 03)

Selected model: **HistGradientBoosting** (selected by Member 02 using train/validation
cross-validation only). The test split is the exact `m2.split_data()` split (seed 42, 20%),
and was not used for tuning or model selection.

| Metric | Value |
|---|---|
| Accuracy | 0.8252 |
| Precision (yes) | 0.3580 |
| Recall (yes) | 0.6229 |
| F1 (yes) | 0.4546 |
| ROC-AUC | 0.8014 |
| PR-AUC | 0.4575 |
| Specificity | 0.8520 |
| Threshold | 0.50 |

Confusion matrix: TP=659, FP=1182,
TN=6803, FN=399. Test positive rate:
0.1170.

## Reliability note
The tuned model uses `class_weight='balanced'`; `predict_proba` values are shifted by the
class weights and are **not calibrated probabilities**. They are used as relative scores for
ranking clients. Train-only out-of-fold Brier score: **0.1578**. The reliability plot
uses out-of-fold predictions on the TRAIN split only, so no test information is used for
calibration assessment. Treat the displayed values as prediction scores, not as the literal
chance of subscription.

## Artifacts
- `test_predictions.csv`, `confusion_matrix.csv`, `classification_report.txt`,
  `test_metrics.json`, `threshold_analysis.csv`, `confidence_bands.csv`,
  `reliability_calibration.csv`
- `../visualizations/`: confusion_matrix.png, roc_curve.png, precision_recall_curve.png,
  threshold_analysis.png, reliability_calibration.png, score_distribution.png
