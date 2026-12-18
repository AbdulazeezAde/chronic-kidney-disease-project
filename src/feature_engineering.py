import numpy as np
import pandas as pd

from .data_cleaning import BASE_CATEGORICAL, BASE_NUMERIC

DERIVED_NUMERIC = [
    "egfr",
    "bun_creatinine_ratio",
    "missing_count",
    "high_bp",
    "high_creatinine",
    "anemia_flag",
    "age_sc",
    "bu_sc",
    "hemo_age",
]


def _unique(seq):
    seen = set()
    out = []
    for x in seq:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def ckd_epi_2021(creatinine, age, sex):
    """
    Race-free 2021 CKD-EPI creatinine equation.

    sex:
        1 = male
        0 = female
    """

    creatinine = pd.to_numeric(creatinine, errors="coerce")
    age = pd.to_numeric(age, errors="coerce")
    sex = pd.to_numeric(sex, errors="coerce")

    valid = (
        creatinine.notna()
        & age.notna()
        & sex.notna()
        & (creatinine > 0)
        & (age > 0)
    )

    egfr = pd.Series(np.nan, index=creatinine.index)

    if valid.any():
        scr = creatinine[valid].astype(float)
        a = age[valid].astype(float)
        s = sex[valid].astype(float)

        female = s == 0

        kappa = np.where(female, 0.7, 0.9)
        alpha = np.where(female, -0.241, -0.302)
        sex_factor = np.where(female, 1.012, 1.0)

        ratio = scr.values / kappa

        vals = (
            142
            * np.minimum(ratio, 1.0) ** alpha
            * np.maximum(ratio, 1.0) ** (-1.200)
            * (0.9938 ** a.values)
            * sex_factor
        )

        egfr.loc[valid] = vals

    return egfr


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    for col in BASE_NUMERIC:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "sex" in df.columns:
        df["sex"] = pd.to_numeric(df["sex"], errors="coerce")

    if {"sc", "age", "sex"}.issubset(df.columns):
        df["egfr"] = ckd_epi_2021(df["sc"], df["age"], df["sex"])

    if {"bu", "sc"}.issubset(df.columns):
        df["bun_creatinine_ratio"] = df["bu"] / (df["sc"] + 1e-6)

    if "sc" in df.columns:
        df["high_creatinine"] = np.where(
            df["sc"].notna(),
            (df["sc"] > 1.3).astype(float),
            np.nan,
        )

    if "bp" in df.columns:
        df["high_bp"] = np.where(
            df["bp"].notna(),
            (df["bp"] > 90).astype(float),
            np.nan,
        )
    elif {"systolic_bp", "diastolic_bp"}.issubset(df.columns):
        df["high_bp"] = np.where(
            df["systolic_bp"].notna() | df["diastolic_bp"].notna(),
            ((df["systolic_bp"] > 130) | (df["diastolic_bp"] > 80)).astype(float),
            np.nan,
        )

    if "hemo" in df.columns:
        sex = (
            df["sex"]
            if "sex" in df.columns
            else pd.Series(np.nan, index=df.index)
        )

        threshold = np.where(sex == 1, 13.0, 12.0)

        df["anemia_flag"] = np.where(
            df["hemo"].notna(),
            (df["hemo"] < threshold).astype(float),
            np.nan,
        )

    if {"age", "sc"}.issubset(df.columns):
        df["age_sc"] = df["age"] * df["sc"]

    if {"bu", "sc"}.issubset(df.columns):
        df["bu_sc"] = df["bu"] * df["sc"]

    if {"hemo", "age"}.issubset(df.columns):
        df["hemo_age"] = df["hemo"] * df["age"]

    feature_cols = [
        c for c in BASE_NUMERIC + BASE_CATEGORICAL if c in df.columns
    ]

    if feature_cols:
        df["missing_count"] = df[feature_cols].isna().sum(axis=1)
    else:
        df["missing_count"] = 0

    return df


def get_feature_columns(df: pd.DataFrame):
    numeric_candidates = _unique(BASE_NUMERIC + DERIVED_NUMERIC)

    numeric = [c for c in numeric_candidates if c in df.columns]
    categorical = [c for c in BASE_CATEGORICAL if c in df.columns]

    numeric = [c for c in numeric if c not in categorical]

    return numeric, categorical