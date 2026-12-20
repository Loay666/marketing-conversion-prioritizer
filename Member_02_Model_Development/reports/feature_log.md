# Feature log (Member 02)

| Action | Feature | Reason |
|---|---|---|
| Removed | `duration` | Known only after the call -> leakage; not usable for pre-contact ranking |
| Removed | `campaign` | Excluded by Member 01 (not known before contact); keeps the model consistent with M1's Streamlit form |
| Added | `was_contacted_before` | `pdays > 0` (M1's cleaned file uses 0 for never contacted; raw uses -1) |
| Removed | `previously_contacted` | M1's column, identical to `was_contacted_before`; re-derived in the pipeline |
| Added | `previous_success` | Previous campaign outcome == success |
| Added | `has_any_loan` | housing loan OR personal loan |
| Added | `has_negative_balance` | Flag for overdrawn clients |
| Added | `age_group` | <30, 30-44, 45-59, 60+ |
| Kept | `month` | Kept as a category: converting it to a number hurt scores (seasonal effect is non-linear) |
| Modified | `pdays` | never contacted (<= 0) -> NaN, then median imputation |
| Modified | `balance` | Signed log transform (heavy right tail and negatives) |
| Modified | `previous` | Capped at 10 (outliers) |
| Kept as level | `unknown` | A recorded category on job/education/contact/poutcome, not a missing value |

Baselines use genuine sklearn defaults (`class_weight=None`). `class_weight='balanced'` is a
separate imbalance experiment and is the configuration tuned for the final candidate, because
the positive class is only ~11.7% of clients. No resampling is used (no leakage risk).
