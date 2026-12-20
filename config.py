"""Central configuration for the Marketing Conversion Prioritizer.

Single source of truth for paths, constants and artifact locations. Every other
module (``src/*``, ``app.py``, the notebook, the tests) imports from here, so a
path or constant is never hard-coded twice.

The three Member folders are read-only inputs. This module never writes to them.
"""
from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
RAW_CSV = DATA_DIR / "bank-full.csv"
RAW_CSV_ALT = RAW_DIR / "bank-full.csv"
CLEANED_CSV = PROCESSED_DIR / "bank_marketing_cleaned.csv"

MODELS_DIR = ROOT / "models"
OUTPUTS_DIR = ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
REPORTS_DIR = OUTPUTS_DIR / "reports"
DOCS_DIR = ROOT / "docs"

# The project shipped under two different folder spellings. Accept both so the
# code works on the local copy and on the GitHub layout without edits.
_MEMBER_DIRS = {
    "member_01": ("Member_01_Data_EDA", "M1-Aya"),
    "member_02": ("Member_02_Model_Development",),
    "member_03": ("Member_03_Evaluation_Deployment", "Member_03_Evaluation_XAI_Deployment"),
}


def _resolve(*names: str) -> Path:
    """Return the first existing directory among ``names`` (or the first name)."""
    for name in names:
        candidate = ROOT / name
        if candidate.is_dir():
            return candidate
    return ROOT / names[0]


M1_DIR = _resolve(*_MEMBER_DIRS["member_01"])
M2_DIR = _resolve(*_MEMBER_DIRS["member_02"])
M3_DIR = _resolve(*_MEMBER_DIRS["member_03"])

# Member 01's cleaned dataset (the exact file Member 02 trained on).
M1_CLEANED_XLSX = M1_DIR / "bank_marketing_cleaned.xlsx"
M1_CLEANED_CSV = M1_DIR / "bank_marketing_cleaned.csv"
M1_NOTEBOOK = M1_DIR / "Data_&_EDA_.ipynb"

# Member 02 / 03 artifacts, read only.
M2_MODELS = M2_DIR / "models"
M2_REPORTS = M2_DIR / "reports"
M2_BEST_MODEL = M2_MODELS / "best_model.joblib"
M2_MODEL_INFO = M2_MODELS / "model_info.json"
M2_SCHEMA = M2_MODELS / "input_schema.json"
M2_TUNED = {name: M2_MODELS / f"{name}_tuned.joblib"
            for name in ("LogisticRegression", "RandomForest", "HistGradientBoosting")}

M3_REPORTS = M3_DIR / "reports"
M3_VIZ = M3_DIR / "visualizations"

# Root-level artifacts produced by ``src/train.py`` and consumed by the app.
MODEL_PATH = MODELS_DIR / "best_model.joblib"
SCHEMA_PATH = MODELS_DIR / "input_schema.json"
MODEL_INFO_PATH = MODELS_DIR / "model_info.json"
OPERATING_POINT_PATH = MODELS_DIR / "operating_point.json"

# ----------------------------------------------------------------------- modelling
TARGET = "y"
POSITIVE_LABEL = "yes"
RANDOM_STATE = 42
TEST_SIZE = 0.2

# Not available before the marketing call -> must never be used as a feature.
LEAKAGE_COLS = ["duration", "campaign"]
# Added by Member 01 during cleaning; re-derived inside the pipeline instead.
DERIVED_COLS = ["previously_contacted"]

# Default operating point. 0.50 keeps the verified baseline behaviour; the
# train-OOF-optimal threshold is stored in ``operating_point.json``.
DECISION_THRESHOLD = 0.50
PRIORITY_BANDS = (0.25, 0.50)  # <0.25 Low, 0.25-0.50 Medium, >=0.50 High

MODEL_NAMES = ("LogisticRegression", "RandomForest", "HistGradientBoosting")
# Scaling is only meaningful for the linear model; trees are scale invariant.
SCALE_BY_MODEL = {"LogisticRegression": True, "RandomForest": False,
                  "HistGradientBoosting": False}

CV_FOLDS = 5
N_ITER_SEARCH = 10

# ------------------------------------------------------------------------- display
APP_TITLE = "Bank Marketing Conversion Prioritizer"
APP_ICON = "🏦"

__all__ = [name for name in dir() if not name.startswith("_")]
