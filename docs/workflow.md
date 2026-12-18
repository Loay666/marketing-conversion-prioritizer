# Workflow

Current phase: **template**. Stop here until the group starts implementation on purpose.

## 1. Template (this commit)

Folders, docs, notebook outlines, and module TODOs. No data file and no estimator.

## 2. Data, owned by Member 01

- Obtain `bank-full.csv` and keep it in `data/raw/` only.
- Confirm `y`, the `duration` leakage rule, `pdays = -1`, and the `unknown` categories.
- Write cleaning rules, then implement `data_loader.py` and `data_cleaning.py`.
- Fill the four Member 01 notebooks with the checks those rules require.
- Add input checks for the future form in `input_validation.py`.

## 3. Modeling, owned by Member 02

- Split with the seed and test size in `config.py`. Use a stratified split because `y` is uneven in the UCI description.
- Fit preprocessing inside the training portion.
- Build features that exist before the call. Leave `duration` out.
- Record an untuned baseline, then cross-validate, then tune a small search space.
- Compare models on validation scores and training time.
- Save the chosen pipeline under `Member_02_Model_Development/models/` later, still preferably out of Git if the file is large. Expose scoring only through `predict.py`.

## 4. Evaluation and delivery, owned by Member 03

- Score the untouched test set once.
- Report classification metrics and the share of `yes` outcomes in the top contact slice.
- Review error slices and whether predicted probabilities are reliable enough for `PRIORITY_THRESHOLD`.
- Add SHAP explanations for the selected model.
- Connect `streamlit_results.py` to saved scores.
- Use `deployment_utils.py` to document how a teammate reruns the local app. Do not deploy in the template.

## 5. Integration

`app.py` becomes the single entry: input checks from Member 01, scores from Member 02, explanation and layout from Member 03. See `docs/integration_guide.md`.

## Rules that do not change

- No fitting of learned preprocessing on the test rows.
- No model selection by repeatedly checking the final test set.
- No use of `duration` for pre-contact ranking.
- No treating `pdays = -1` as a numeric delay.
- No silent drop of categorical `unknown` without a written rule.
