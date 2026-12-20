"""Dataset access, data-quality checks and the data-driven insights.

This module is the only place that knows *where* the data lives and how it is
encoded. It reads Member 01's cleaned output (the exact file Member 02 trained
on) and falls back to the raw UCI file, so the project still runs from a clean
clone.

Nothing here writes to disk.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src import cfg

RAW_URL = ("https://archive.ics.uci.edu/static/public/222/"
           "bank+marketing.zip")

# Column semantics used by the documentation and the Streamlit form.
NUMERIC_COLUMNS = ["age", "balance", "day", "duration", "campaign", "pdays", "previous"]
CATEGORICAL_COLUMNS = ["job", "marital", "education", "default", "housing", "loan",
                       "contact", "month", "poutcome"]
TARGET_VALUES = ("no", "yes")


# ------------------------------------------------------------------ path resolution
def dataset_path() -> Path:
    """Return the first available dataset, preferring Member 01's cleaned file."""
    for candidate in (cfg.M1_CLEANED_XLSX, cfg.M1_CLEANED_CSV, cfg.CLEANED_CSV,
                      cfg.RAW_CSV, cfg.RAW_CSV_ALT):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        "No dataset found. Expected Member 01's cleaned file at "
        f"{cfg.M1_CLEANED_XLSX} or the raw UCI file at {cfg.RAW_CSV}. "
        f"Download it from {RAW_URL} and unzip bank-full.csv into data/."
    )


def _read(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in {".xlsx", ".xls"}:
        frame = pd.read_excel(path)
    else:
        # sep=None sniffs ';' (raw UCI) or ',' (cleaned CSV).
        frame = pd.read_csv(path, sep=None, engine="python")
    frame.columns = [str(c).strip().strip('"') for c in frame.columns]
    for column in frame.columns:
        if not pd.api.types.is_numeric_dtype(frame[column]):
            frame[column] = frame[column].astype(str).str.strip().str.strip('"')
    return frame


def load_raw_frame() -> pd.DataFrame:
    """The uncleaned UCI table (used only for the before/after comparison)."""
    for candidate in (cfg.RAW_CSV, cfg.RAW_CSV_ALT):
        if candidate.is_file():
            return _read(candidate)
    raise FileNotFoundError(
        f"Raw UCI file not found at {cfg.RAW_CSV}. Download {RAW_URL} "
        "and extract bank-full.csv into data/."
    )


def load_clean_frame() -> pd.DataFrame:
    """Member 01's cleaned table, including the target column."""
    frame = _read(dataset_path())
    if cfg.TARGET not in frame.columns:
        raise ValueError(f"Target column '{cfg.TARGET}' missing from {dataset_path()}")
    return frame


# ----------------------------------------------------------------------- X / y split
def load_xy() -> tuple[pd.DataFrame, pd.Series]:
    """Return raw features ``X`` and a validated binary target ``y`` (yes=1)."""
    frame = load_clean_frame()
    y = frame[cfg.TARGET]
    if not pd.api.types.is_numeric_dtype(y):
        y = y.astype(str).str.strip().str.lower().map({"yes": 1, "no": 0})
    if y.isna().any():
        bad = sorted(set(frame.loc[y.isna(), cfg.TARGET].astype(str)))
        raise ValueError(f"Target contains values other than yes/no: {bad}")
    return frame.drop(columns=[cfg.TARGET]), y.astype(int)


def get_split():
    """The one official split, shared with Members 02 and 03.

    Delegates to ``m02_pipeline.split_data`` so the test rows are *provably* the
    same ones the baseline was evaluated on.
    """
    import m02_pipeline as m2  # read-only reuse of the protected module

    X, y = load_xy()
    return m2.split_data(X, y)


# --------------------------------------------------------------------- data quality
def _profile(frame: pd.DataFrame, label: str) -> dict:
    unknowns = {c: int((frame[c].astype(str) == "unknown").sum())
                for c in frame.columns if (frame[c].astype(str) == "unknown").any()}
    return {
        "stage": label,
        "rows": int(len(frame)),
        "columns": int(frame.shape[1]),
        "missing_cells": int(frame.isna().sum().sum()),
        "duplicate_rows": int(frame.duplicated().sum()),
        "negative_pdays": int((frame["pdays"] < 0).sum()) if "pdays" in frame else 0,
        "unknown_cells": int(sum(unknowns.values())),
        "target_yes": int((frame[cfg.TARGET].astype(str) == "yes").sum())
        if cfg.TARGET in frame else None,
    }


def quality_report() -> pd.DataFrame:
    """Before/after cleaning profile.

    "Before" is the raw UCI file. If it is absent, only the cleaned stage is
    returned (the function never invents numbers).
    """
    stages = []
    try:
        stages.append(_profile(load_raw_frame(), "raw (UCI)"))
    except FileNotFoundError:
        pass
    stages.append(_profile(load_clean_frame(), "cleaned (Member 01)"))
    return pd.DataFrame(stages).set_index("stage")


def describe() -> pd.DataFrame:
    """Descriptive statistics for the cleaned table (numeric and categorical)."""
    frame = load_clean_frame()
    numeric = frame.select_dtypes("number").describe().T
    numeric["dtype"] = "numeric"
    categorical = frame.select_dtypes(exclude="number").describe().T
    categorical["dtype"] = "categorical"
    return pd.concat([numeric, categorical])


def unique_values() -> pd.Series:
    """Number of distinct values per column, with the actual levels for small columns."""
    frame = load_clean_frame()
    out = {}
    for column in frame.columns:
        levels = sorted(frame[column].astype(str).unique())
        out[column] = levels if len(levels) <= 12 else f"{len(levels)} distinct values"
    return pd.Series(out, name="unique_values")


def leakage_audit() -> pd.DataFrame:
    """Document which columns are usable as pre-contact features."""
    frame = load_clean_frame()
    rows = []
    for column in frame.columns:
        if column == cfg.TARGET:
            role, reason = "target", "label to predict"
        elif column in cfg.LEAKAGE_COLS:
            role, reason = "excluded", "only known during/after the marketing call"
        elif column in cfg.DERIVED_COLS:
            role, reason = "excluded", "duplicate of a feature re-derived in the pipeline"
        else:
            role, reason = "feature", "known before the call"
        rows.append({"column": column, "dtype": str(frame[column].dtype),
                     "role": role, "reason": reason})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- insights
def _rate_by(column: str) -> pd.DataFrame:
    frame = load_clean_frame()
    grouped = (frame.groupby(column, observed=True)[cfg.TARGET]
               .agg(clients="size", subscribers=lambda s: int((s == "yes").sum())))
    grouped["subscription_rate_%"] = (grouped["subscribers"] / grouped["clients"] * 100).round(2)
    return grouped.sort_values("subscription_rate_%", ascending=False)


def insights() -> list[dict]:
    """Three (plus two) evidence-backed insights computed from the real data."""
    frame = load_clean_frame()
    total = len(frame)
    yes = int((frame[cfg.TARGET] == "yes").sum())
    base = yes / total * 100

    poutcome = _rate_by("poutcome")
    contact = _rate_by("contact")
    jobs = _rate_by("job")
    months = _rate_by("month")
    age = frame.assign(
        age_group=pd.cut(frame["age"], [0, 29, 44, 59, 200],
                         labels=["<30", "30-44", "45-59", "60+"]))
    age_rates = (age.groupby("age_group", observed=True)[cfg.TARGET]
                 .agg(clients="size", subscribers=lambda s: int((s == "yes").sum())))
    age_rates["subscription_rate_%"] = (age_rates["subscribers"] / age_rates["clients"] * 100).round(2)
    age_rates = age_rates.sort_values("subscription_rate_%", ascending=False)

    return [
        {
            "id": 1,
            "title": "The classes are strongly imbalanced",
            "finding": (f"{yes:,} of {total:,} clients subscribed ({base:.2f}%), so a model "
                        f"that always predicts 'no' already scores {100 - base:.2f}% accuracy. "
                        "Accuracy alone is therefore not a useful objective."),
            "evidence": f"target counts: no={total - yes:,}, yes={yes:,}",
            "implication": ("Use ranking metrics (ROC-AUC / PR-AUC) for selection and report "
                            "precision/recall at an explicit threshold."),
        },
        {
            "id": 2,
            "title": "A successful previous campaign is the strongest behavioural signal",
            "finding": (f"Clients whose last campaign ended in 'success' subscribed at "
                        f"{poutcome.loc['success', 'subscription_rate_%']:.2f}%, versus "
                        f"{poutcome.loc['unknown', 'subscription_rate_%']:.2f}% for clients with "
                        f"no recorded outcome — a "
                        f"{poutcome.loc['success', 'subscription_rate_%'] / max(poutcome.loc['unknown', 'subscription_rate_%'], 0.01):.1f}x difference."),
            "evidence": "subscription rate by poutcome: "
                        + ", ".join(f"{k}={v:.2f}%" for k, v in
                                    poutcome["subscription_rate_%"].items()),
            "implication": ("Previous-outcome flags belong in the model and should drive the "
                            "contact priority list."),
        },
        {
            "id": 3,
            "title": "The contact channel and the calendar month matter as much as the client",
            "finding": (f"'cellular' converts at {contact.loc['cellular', 'subscription_rate_%']:.2f}% "
                        f"versus {contact.loc['unknown', 'subscription_rate_%']:.2f}% when the "
                        f"channel was not recorded; the best month is "
                        f"{months.index[0]} ({months['subscription_rate_%'].iloc[0]:.2f}%, "
                        f"only {int(months['clients'].iloc[0]):,} clients) and the worst is "
                        f"{months.index[-1]} ({months['subscription_rate_%'].iloc[-1]:.2f}%, "
                        f"{int(months['clients'].iloc[-1]):,} clients — the month with the "
                        "largest call volume)."),
            "evidence": "best/worst month and channel rates computed on all 45,211 rows",
            "implication": ("Channel availability and campaign timing are levers the business "
                            "controls, not just client attributes."),
        },
        {
            "id": 4,
            "title": "Age is non-linear: the youngest and oldest clients convert most",
            "finding": (f"The 60+ group converts at {age_rates.loc['60+', 'subscription_rate_%']:.2f}% "
                        f"and the <30 group at {age_rates.loc['<30', 'subscription_rate_%']:.2f}%, "
                        f"while the two middle groups (30-44: {age_rates.loc['30-44', 'subscription_rate_%']:.2f}%, "
                        f"45-59: {age_rates.loc['45-59', 'subscription_rate_%']:.2f}%) — which hold "
                        f"{(age_rates.loc['30-44', 'clients'] + age_rates.loc['45-59', 'clients']) / total:.0%} "
                        f"of all clients — convert below the {base:.2f}% average."),
            "evidence": "subscription rate by age band: "
                        + ", ".join(f"{k}={v:.2f}%" for k, v in
                                    age_rates["subscription_rate_%"].items()),
            "implication": "Age must be modelled non-linearly (trees or age bands), not linearly.",
        },
        {
            "id": 5,
            "title": "Occupation is a strong proxy for disposable income and availability",
            "finding": (f"{jobs.index[0]} converts at {jobs['subscription_rate_%'].iloc[0]:.2f}% "
                        f"and {jobs.index[-1]} at {jobs['subscription_rate_%'].iloc[-1]:.2f}%, a "
                        f"spread of {jobs['subscription_rate_%'].iloc[0] - jobs['subscription_rate_%'].iloc[-1]:.1f} "
                        "percentage points."),
            "evidence": "subscription rate by job, all 12 levels",
            "implication": ("Job is a legitimate pre-contact feature, but it can proxy for "
                            "socio-economic status — a fairness consideration (see MODEL_CARD)."),
        },
    ]


__all__ = [
    "dataset_path", "load_raw_frame", "load_clean_frame", "load_xy", "get_split",
    "quality_report", "describe", "unique_values", "leakage_audit", "insights",
    "NUMERIC_COLUMNS", "CATEGORICAL_COLUMNS", "RAW_URL",
]
