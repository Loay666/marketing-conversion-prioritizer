"""Member 02 - shared preprocessing, feature engineering and data split.

Everything that touches the data lives INSIDE the sklearn Pipeline, so the saved
model accepts RAW client rows (same columns as bank-full.csv without `y`) and
no leakage is possible during cross-validation.

Member 03 must use `split_data()` so the test set is exactly the same one that
Member 02 never touched.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODELS_DIR = HERE / "models"
REPORTS_DIR = HERE / "reports"

TARGET = "y"
RANDOM_STATE = 42
TEST_SIZE = 0.2
# Excluded by Member 01's notebook as not available before contacting the client:
#   duration -> known only after the call; campaign -> contacts made during the current campaign
LEAKAGE_COLS = ["duration", "campaign"]
# Added by Member 01 during cleaning; it is just (pdays > 0), so we re-derive it inside the
# pipeline instead of asking the user for it (and avoid a duplicated feature).
DERIVED_COLS = ["previously_contacted"]
MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}


# --------------------------------------------------------------------------- data
def find_data() -> Path:
    """Find Member 01's cleaned dataset (the exact file used by M2), with fallbacks."""
    candidates = [
        ROOT / "M1-Aya" / "bank_marketing_cleaned.xlsx",
        ROOT / "Member_01_Data_EDA" / "bank_marketing_cleaned.xlsx",
        ROOT / "M1-Aya" / "bank_marketing_cleaned.csv",
        HERE / "bank_marketing_cleaned.xlsx",
        ROOT / "data" / "processed" / "bank_marketing_cleaned.csv",
        ROOT / "data" / "raw" / "bank-full.csv",
        ROOT / "data" / "bank-full.csv",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        "No dataset found. Expected Member 01's cleaned file at "
        "M1-Aya/bank_marketing_cleaned.xlsx or the raw file at data/bank-full.csv."
    )


def load_data(path: str | Path | None = None) -> tuple[pd.DataFrame, pd.Series]:
    """Return raw X (all original columns except y) and binary y (yes=1)."""
    path = Path(path) if path else find_data()
    if path.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path, sep=None, engine="python")  # handles ';' (UCI) or ','
    df.columns = [str(c).strip().strip('"') for c in df.columns]
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].astype(str).str.strip().str.strip('"')
    if TARGET not in df.columns:
        raise ValueError(f"Target column '{TARGET}' not found in {path}")
    y = df[TARGET]
    if not pd.api.types.is_numeric_dtype(y):
        y = y.str.lower().map({"yes": 1, "no": 0})
    if y.isna().any():
        raise ValueError("Target contains values other than yes/no.")
    return df.drop(columns=TARGET), y.astype(int)


def split_data(X: pd.DataFrame, y: pd.Series):
    """The ONE official split. Stratified, fixed seed. M3 reuses it for the final test."""
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)


# ------------------------------------------------------------- feature engineering
def drop_leakage(X: pd.DataFrame) -> pd.DataFrame:
    """Baseline preparation (no new features): only remove post-call columns."""
    return X.drop(columns=[c for c in LEAKAGE_COLS if c in X.columns]).copy()


def engineer_features(X: pd.DataFrame) -> pd.DataFrame:
    """Stateless, row-wise transformations (safe: nothing is learned from the data).

    Added   : was_contacted_before, previous_success, has_any_loan, has_negative_balance,
              age_group
    Modified: pdays (never contacted -> NaN), balance (-> signed log), previous (cap 10)
    Removed : duration + campaign (not known before contact, as in M1),
              previously_contacted (M1's column, re-derived as was_contacted_before)

    Works with BOTH encodings of "never contacted": pdays == -1 (raw UCI) and pdays == 0
    (Member 01's cleaned file), because contacted means pdays > 0 in either case.
    """
    X = drop_leakage(X)
    X = X.drop(columns=[c for c in DERIVED_COLS if c in X.columns])
    if "pdays" in X:
        X["was_contacted_before"] = (X["pdays"] > 0).astype(int)
        X["pdays"] = X["pdays"].where(X["pdays"] > 0, np.nan).astype(float)
    if "poutcome" in X:
        X["previous_success"] = (X["poutcome"] == "success").astype(int)
    if {"housing", "loan"} <= set(X.columns):
        X["has_any_loan"] = ((X["housing"] == "yes") | (X["loan"] == "yes")).astype(int)
    if "balance" in X:
        X["has_negative_balance"] = (X["balance"] < 0).astype(int)
        X["balance"] = np.sign(X["balance"]) * np.log1p(np.abs(X["balance"]))
    if "age" in X:
        X["age_group"] = pd.cut(X["age"], [0, 29, 44, 59, 200],
                                labels=["<30", "30-44", "45-59", "60+"]).astype(str)
    if "previous" in X:
        X["previous"] = X["previous"].clip(upper=10)
    return X


# --------------------------------------------------------------------- preprocessing
def build_preprocessor(scale: bool = True) -> ColumnTransformer:
    num = Pipeline([("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler() if scale else "passthrough")])
    cat = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    return ColumnTransformer([
        ("num", num, make_column_selector(dtype_include="number")),
        ("cat", cat, make_column_selector(dtype_exclude="number")),
    ])


def build_pipeline(model, scale: bool = True, use_fe: bool = True) -> Pipeline:
    """raw rows -> feature engineering -> imputation/encoding/scaling -> model."""
    fe = FunctionTransformer(engineer_features if use_fe else drop_leakage, validate=False)
    return Pipeline([("fe", fe), ("pre", build_preprocessor(scale)), ("model", model)])


# ------------------------------------------------------------------------- schema
def build_schema(X_train: pd.DataFrame) -> dict:
    """Input contract for Streamlit validation (M1) and the prediction function."""
    feats = {}
    for c in X_train.columns:
        if c in LEAKAGE_COLS or c in DERIVED_COLS:
            continue
        if pd.api.types.is_numeric_dtype(X_train[c]):
            feats[c] = {"type": "numeric", "min": float(X_train[c].min()),
                        "max": float(X_train[c].max()), "median": float(X_train[c].median())}
        else:
            feats[c] = {"type": "categorical",
                        "allowed": sorted(X_train[c].astype(str).unique().tolist())}
    return {"features": feats, "ignored_if_present": LEAKAGE_COLS + DERIVED_COLS,
            "target": TARGET, "positive_class": "yes"}
