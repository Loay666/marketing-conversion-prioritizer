# Presentation outline

Slide titles for the later defense. Leave the result slides blank until the implementation phase. Do not invent metrics.

1. Title — Marketing Conversion Prioritizer, three members, UCI Bank Marketing.
2. Business question — whom should the bank call first for a term deposit.
3. Label — `y`, subscribe `yes` or `no`. Why this is binary classification plus ranking.
4. Data source — `bank-full.csv`, what a row means, why the file is not in Git.
5. Leakage — why `duration` is excluded before contact.
6. Sentinels — what `pdays = -1` means, and where `unknown` appears.
7. Member 01 — understanding, cleaning rules, EDA questions.
8. Member 02 — preprocessing boundary, features, baseline, validation, tuning, comparison.
9. Member 03 — test metrics, errors, reliability, SHAP, results screen.
10. Demo plan — input check then ranked list. Mark as not built while the app is still a placeholder.
11. Limits — class imbalance, campaign timing, and attributes that need a fairness comment (`age`, `job`, `marital`).
12. Work split and next step.

TODO: Add speaker names and timing when the group assigns them. TODO: Replace slides 8–10 with real evidence only after models exist.
