# Error analysis - final test set

| Outcome | Clients | Share |
|---|---:|---:|
| TP (correct yes) | 659 | 0.073 |
| TN (correct no) | 6803 | 0.752 |
| FP (over-contacted) | 1182 | 0.131 |
| FN (missed subscriber) | 399 | 0.044 |

Total incorrect: **1581**
of 9043 clients.

## Patterns in misclassified clients
- False positives are clients scored >= 0.50 who did not subscribe; they cost contact time.
- False negatives are actual subscribers scored < 0.50; they are missed opportunities.
- By previous campaign outcome, the largest absolute miss counts: unknown (332 missed of 657 actual subscribers, support 7370); failure (47 missed of 140 actual subscribers, support 1012); other (20 missed of 62 actual subscribers, support 355).
- Recall and precision by job, contact channel, month and age group are in
  `error_analysis_by_group.csv`. Low-support groups have unstable rates and should not be
  over-interpreted.

These are descriptive associations in the test set, not causal findings. They are used to
understand errors only; no model or threshold was changed based on them.
