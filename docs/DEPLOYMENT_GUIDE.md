# Deployment Guide

How to run the project locally and deploy it online. Every command is copy-paste ready
and assumes the repository root as the working directory unless stated otherwise.

---

## 1. Prerequisites

| Requirement | Version |
|---|---|
| Python | 3.11 (verified: 3.11.2; 3.10–3.12 should work) |
| pip | latest (`python -m pip install --upgrade pip`) |
| Disk | ~150 MB for the virtual environment + packages |
| Optional | raw `data/bank-full.csv` (only for the raw-vs-cleaned comparison; see `data/README.md`) |

The dataset the app needs (`Member_01_Data_EDA/bank_marketing_cleaned.xlsx`) and all model
and evaluation artifacts (`models/`, `outputs/`) are committed, so **no training is needed
to run the app**.

---

## 2. Local setup

### Windows (PowerShell)

```powershell
cd "path\to\marketing-conversion-prioritizer"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### macOS / Linux

```bash
cd path/to/marketing-conversion-prioritizer
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Run the app

```bash
streamlit run app.py
```

Open <http://localhost:8501>. The app has five sections in the sidebar:

| Section | What it shows |
|---|---|
| **Overview** | model summary, final test metrics, threshold note, dataset facts |
| **Client Input & Prediction** | validated client form, threshold slider, ranking score, priority band, local SHAP explanation, CSV batch scoring |
| **Explainability** | global SHAP importance, beeswarm, saved waterfalls, live local explanation for the last scored client |
| **Model Performance** | test metrics, operating-point table, model comparison, curves, error analysis, reliability |
| **Data & Insights** | before/after cleaning, leakage audit, three data-driven insights, feature-engineering catalogue, preprocessing steps |

The app only reads artifacts from disk; it never trains. If an artifact is missing it shows
a warning telling you which command regenerates it, instead of crashing.

### Reproduce the pipeline from scratch (optional)

```bash
python -m src.train            # 5-fold CV for 3 algorithms, selects best, saves models/  (~25 s)
python -m src.evaluate         # final test metrics, error analysis, threshold study -> outputs/
python -m src.explainability   # SHAP global + local -> outputs/
```

Variants:

```bash
python -m src.train --tune     # re-run RandomizedSearchCV (10 iterations, ~2-4 min)
python -m src.train --fast     # 2 folds / 2 iterations smoke test
```

### Run the tests

```bash
python -m pytest -q                    # everything (~3 min)
python -m pytest tests/test_data.py -q # a single module
```

### Run the notebook

```bash
python -m jupyter nbconvert --to notebook --execute --inplace Final_Project.ipynb
```

or open `Final_Project.ipynb` in Jupyter/VS Code and run all cells. It imports `src.*`
and runs the full pipeline end-to-end.

---

## 3. Online deployment

### Option A — Streamlit Community Cloud (recommended, free)

1. Push the repository to GitHub (see §4). Make sure `app.py`, `requirements.txt`,
   `config.py`, `src/`, `models/`, `outputs/` and `Member_01_Data_EDA/bank_marketing_cleaned.xlsx`
   are on the default branch.
2. Go to <https://share.streamlit.io> and sign in with GitHub.
3. Click **Create app** → **Deploy a public app from GitHub**.
4. Fill in:
   - **Repository:** `Loay666/marketing-conversion-prioritizer`
   - **Branch:** `main`
   - **Main file path:** `app.py`
   - **App URL (optional):** e.g. `marketing-conversion-prioritizer`
5. Under **Advanced settings → Python version**, choose **3.11** (3.12 should also work).
6. Click **Deploy**. The first build installs `requirements.txt` (about 2–4 minutes because
   of `shap`, `streamlit` and `scikit-learn`).
7. Share the generated URL, e.g. `https://<app-name>.streamlit.app`.

Notes for Streamlit Cloud:

- The cleaned `.xlsx` is ~5 MB and is committed, so the app works without the raw CSV.
- `shap` is the heaviest dependency; if the build exceeds the memory limit (1 GB on the free
  tier), remove `shap` from `requirements.txt` — the app degrades gracefully: the
  Explainability tab shows saved PNG figures and reports instead of live local SHAP.
- No secrets or environment variables are required.
- Cold start after inactivity takes ~30–60 s.

### Option B — Hugging Face Spaces (Streamlit SDK)

1. Create a new Space at <https://huggingface.co/new-space> with **SDK: Streamlit**.
2. Add the Space as a second git remote and push:
   ```bash
   git remote add hf https://huggingface.co/spaces/<username>/marketing-conversion-prioritizer
   git push hf main
   ```
3. Hugging Face requires YAML front-matter at the very top of the Space's `README.md`:
   ```yaml
   ---
   title: Marketing Conversion Prioritizer
   emoji: 🏦
   colorFrom: blue
   colorTo: green
   sdk: streamlit
   sdk_version: 1.68.0
   app_file: app.py
   pinned: false
   ---
   ```
   Add that block in the Space repository after the first push (or keep a dedicated
   `hf` branch that prepends it). Streamlit Cloud does not need it.

### Option C — Any Docker / VM host

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE 8501
HEALTHCHECK CMD curl --fail http://localhost:8501/_stcore/health || exit 1
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
```

```bash
docker build -t marketing-prioritizer .
docker run -p 8501:8501 marketing-prioritizer
```

---

## 4. Publishing to GitHub

The repository is <https://github.com/Loay666/marketing-conversion-prioritizer>.

```bash
# first time only (if .git does not exist)
git init -b main
git remote add origin https://github.com/Loay666/marketing-conversion-prioritizer.git

# every time
git add -A
git commit -m "Rebuild project: src package, tests, docs, app, notebook"
git pull --rebase origin main     # keep history linear, never force-push
git push origin main
```

Authentication: GitHub no longer accepts passwords. Use either
`gh auth login` (GitHub CLI), a personal access token as the password, or SSH
(`git remote set-url origin git@github.com:Loay666/marketing-conversion-prioritizer.git`).

Check what will be committed before pushing:

```bash
git status
git ls-files | grep "bank-full"            # must print nothing (raw data is git-ignored)
# PowerShell equivalent: git ls-files | Select-String "bank-full"
```

---

## 5. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `ModuleNotFoundError: No module named 'm02_pipeline'` | `Member_02_Model_Development/` missing, or `src` imported without the package `__init__` | Run from the repo root; `import src` adds the folder to `sys.path`. Ensure the Member folder exists. |
| `FileNotFoundError: No dataset found` | Neither the cleaned `.xlsx` nor `data/bank-full.csv` exists | Restore `Member_01_Data_EDA/bank_marketing_cleaned.xlsx` or download the raw file (`data/README.md`). |
| `Model artifacts are missing. Run python -m src.train` | `models/best_model.joblib` or `input_schema.json` absent | `python -m src.train` |
| `No saved metrics found. Run python -m src.evaluate` | `outputs/reports/test_metrics.json` absent | `python -m src.evaluate` |
| `Local explanation unavailable: run python -m src.explainability` | `outputs/reports/shap_artifacts.joblib` absent | `python -m src.explainability` |
| `AttributeError: 'ColumnTransformer' object has no attribute 'transformers_'` in your own code | accessing `named_transformers_` before fitting | Use `.transformers` on an unfitted preprocessor, or fit it first. |
| `joblib` prints `KeyError: ...joblib_memmapping_folder...` on Windows at exit | harmless loky resource-tracker noise from parallel CV workers | Ignore; it does not affect results. Set `n_jobs=1` in `cross_validate` to silence it. |
| `streamlit run app.py` opens a blank page | wrong working directory or old Streamlit version | Run from the repo root; `streamlit>=1.50` is required for `width="stretch"`. |
| SHAP waterfall missing | `shap.plots.waterfall` unavailable / incompatible | The code falls back to a contribution bar chart; contribution CSVs are always saved. |
| Port 8501 already in use | another Streamlit instance | `streamlit run app.py --server.port 8502` |

---

## 6. Operational notes

- **No secrets.** The app needs no API keys, tokens or environment variables.
- **Stateless.** Uploaded CSVs are processed in memory and never written to disk.
- **Retraining.** `python -m src.train` rewrites `models/` and `outputs/reports/model_comparison_*.csv`;
  commit the regenerated artifacts so the deployed app stays in sync.
- **Protected folders.** Never write to `Member_01_Data_EDA/`, `Member_02_Model_Development/`
  or `Member_03_Evaluation_Deployment/`. Root code treats them as read-only inputs; all
  generated files go to `models/` and `outputs/`.
