from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

LEAKAGE_COLS = ["duration", "campaign"]
DERIVED_COLS = ["previously_contacted"]
MONTHS = {m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}

CORE_FEATURES = [
    "age", "job", "marital", "education", "default", "housing", "loan",
    "contact", "day", "month", "pdays", "previous", "poutcome",
    "was_contacted_before", "previous_success", "has_any_loan", "has_negative_balance",
    "log_balance", "age_group", "previous_clipped", "is_unknown_contact",
]

EXTENDED_FEATURES = CORE_FEATURES + [
    "previous_failure", "pdays_since_last", "housing_and_loan", "loan_count",
    "balance_band", "day_bin", "month_num", "month_sin", "month_cos", "is_spring",
    "prior_contacts_per_year", "contact_poutcome", "loan_default_flag",
    "age_balance_interaction", "contact_month", "previous_success_contact",
]


def _as_num(df, col, default=np.nan):
    if col not in df.columns:
        return pd.Series(default, index=df.index, dtype=float)
    return pd.to_numeric(df[col], errors="coerce")


def _as_str(df, col, default="unknown"):
    if col not in df.columns:
        return pd.Series(default, index=df.index, dtype=str)
    return df[col].astype(str).str.strip().str.lower().replace({"": default, "nan": default})


def engineer_v2(X: pd.DataFrame, mode: str = "extended") -> pd.DataFrame:
    df = X.copy()
    df = df.drop(columns=[c for c in LEAKAGE_COLS + DERIVED_COLS + ["y"] if c in df.columns], errors="ignore")
    out = pd.DataFrame(index=df.index)

    age = _as_num(df, "age")
    balance = _as_num(df, "balance")
    day = _as_num(df, "day")
    pdays = _as_num(df, "pdays")
    previous = _as_num(df, "previous").clip(lower=0, upper=10)
    job = _as_str(df, "job")
    marital = _as_str(df, "marital")
    education = _as_str(df, "education")
    default = _as_str(df, "default")
    housing = _as_str(df, "housing")
    loan = _as_str(df, "loan")
    contact = _as_str(df, "contact")
    month = _as_str(df, "month")
    poutcome = _as_str(df, "poutcome")

    out["age"] = age
    out["job"] = job
    out["marital"] = marital
    out["education"] = education
    out["default"] = default
    out["housing"] = housing
    out["loan"] = loan
    out["contact"] = contact
    out["day"] = day
    out["month"] = month
    out["pdays"] = pdays
    out["previous"] = previous

    contacted = pdays > 0
    out["was_contacted_before"] = contacted.astype(int)
    out["pdays_since_last"] = pdays.where(contacted, np.nan)
    out["previous_success"] = (poutcome == "success").astype(int)
    out["previous_failure"] = (poutcome == "failure").astype(int)
    out["previous_clipped"] = previous
    out["poutcome"] = poutcome

    out["log_balance"] = np.sign(balance) * np.log1p(balance.abs())
    out["has_negative_balance"] = (balance < 0).astype(int)
    has_housing = (housing == "yes").astype(int)
    has_loan = (loan == "yes").astype(int)
    out["has_any_loan"] = ((has_housing + has_loan) > 0).astype(int)
    out["housing_and_loan"] = (has_housing * has_loan).astype(int)
    out["loan_count"] = has_housing + has_loan
    out["loan_default_flag"] = ((default == "yes") & (out["has_any_loan"] == 1)).astype(int)

    out["age_group"] = pd.cut(age, [0, 29, 44, 59, 200], labels=["lt30", "30-44", "45-59", "60plus"]).astype(str)
    out["balance_band"] = pd.cut(balance, [-np.inf, -1000, 0, 500, 2000, 10000, np.inf],
                                 labels=["neg1000", "neg1k_0", "0_500", "500_2k", "2k_10k", "10kplus"]).astype(str)
    out["day_bin"] = pd.cut(day, [0, 10, 20, 31], labels=["early", "mid", "late"]).astype(str)

    month_num = month.map(MONTHS).astype(float)
    out["month_num"] = month_num
    out["month_sin"] = np.sin(2 * np.pi * month_num / 12)
    out["month_cos"] = np.cos(2 * np.pi * month_num / 12)
    out["is_spring"] = month_num.between(3, 5).astype(int)

    out["prior_contacts_per_year"] = previous / (1 + out["pdays_since_last"].fillna(1000) / 365)
    out["contact_poutcome"] = contact + "_" + poutcome
    out["contact_month"] = contact + "_" + month
    out["previous_success_contact"] = out["previous_success"].astype(str) + "_" + contact
    out["age_balance_interaction"] = out["age_group"] + "_" + out["balance_band"]
    out["is_unknown_contact"] = (contact == "unknown").astype(int)

    cols = CORE_FEATURES if mode == "core" else EXTENDED_FEATURES
    return out[cols]


class FeatureEngineerV2(BaseEstimator, TransformerMixin):
    def __init__(self, mode: str = "extended"):
        self.mode = mode

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return engineer_v2(X, self.mode)

    def get_feature_names_out(self, input_features=None):
        return np.array(CORE_FEATURES if self.mode == "core" else EXTENDED_FEATURES, dtype=object)


def fe_core(X):
    return engineer_v2(X, "core")


def fe_extended(X):
    return engineer_v2(X, "extended")
