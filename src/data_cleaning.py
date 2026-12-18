import re

import numpy as np
import pandas as pd

from .config import TARGET_COL

BASE_NUMERIC = [
    "age",
    "bp",
    "sg",
    "al",
    "su",
    "bgr",
    "bu",
    "sc",
    "sod",
    "pot",
    "hemo",
    "pcv",
    "wbcc",
    "rbcc",
    "systolic_bp",
    "diastolic_bp",
    "acr",
    "egfr",
]

BASE_CATEGORICAL = [
    "rbc",
    "pc",
    "pcc",
    "ba",
    "htn",
    "dm",
    "cad",
    "appet",
    "pe",
    "ane",
    "sex",
]

COLUMN_MAP = {
    "classification": "target",
    "class": "target",
    "ckd_status": "target",
    "ckd": "target",
    "target": "target",
    "kidney_disease": "target",
    "kidney_disease_status": "target",

    "blood_pressure": "bp",
    "bp": "bp",
    "diastolic_bp": "bp",

    "specific_gravity": "sg",
    "specificgravity": "sg",

    "albumin": "al",
    "urine_albumin": "al",
    "albumin_semiquant": "al",

    "sugar": "su",
    "urine_sugar": "su",

    "red_blood_cells": "rbc",

    "pus_cell": "pc",
    "pus_cells": "pc",

    "pus_cell_clumps": "pcc",
    "puscellclumps": "pcc",

    "bacteria": "ba",

    "blood_glucose_random": "bgr",
    "blood_glucose": "bgr",
    "glucose": "bgr",

    "blood_urea": "bu",
    "bloodurea": "bu",
    "urea": "bu",
    "bun": "bu",

    "serum_creatinine": "sc",
    "serumcreatinine": "sc",
    "creatinine": "sc",

    "sodium": "sod",
    "sodium_se": "sod",

    "potassium": "pot",
    "potassium_se": "pot",

    "hemoglobin": "hemo",
    "hemoglobin_gm_dl": "hemo",

    "packed_cell_volume": "pcv",
    "hematocrit": "pcv",

    "white_blood_cell_count": "wbcc",
    "wbc_count": "wbcc",
    "wbc": "wbcc",

    "red_blood_cell_count": "rbcc",
    "rbc_count": "rbcc",

    "hypertension": "htn",
    "hbp": "htn",

    "diabetes_mellitus": "dm",
    "diabetes": "dm",

    "coronary_artery_disease": "cad",
    "cad": "cad",

    "appetite": "appet",

    "pedal_edema": "pe",
    "edema": "pe",

    "aanemia": "ane",
    "anemia": "ane",

    "sex": "sex",
    "gender": "sex",

    "systolic_blood_pressure": "systolic_bp",
    "sbp": "systolic_bp",

    "diastolic_blood_pressure": "diastolic_bp",
    "dbp": "diastolic_bp",

    "urine_albumin_creatinine_ratio": "acr",
    "albumin_creatinine_ratio": "acr",

    "egfr": "egfr",
}

TARGET_POSITIVE = {
    "ckd",
    "chronic kidney disease",
    "chronic_kidney_disease",
    "yes",
    "y",
    "true",
    "positive",
    "disease",
    "1",
    "1.0",
}

TARGET_NEGATIVE = {
    "notckd",
    "not ckd",
    "no ckd",
    "no",
    "n",
    "false",
    "negative",
    "normal",
    "healthy",
    "0",
    "0.0",
}

BINARY_MAPS = {
    "rbc": {
        "abnormal": 1,
        "normal": 0,
        "present": 1,
        "absent": 0,
        "yes": 1,
        "no": 0,
        "1": 1,
        "0": 0,
    },
    "pc": {
        "abnormal": 1,
        "normal": 0,
        "present": 1,
        "absent": 0,
        "1": 1,
        "0": 0,
    },
    "pcc": {
        "present": 1,
        "absent": 0,
        "yes": 1,
        "no": 0,
        "1": 1,
        "0": 0,
    },
    "ba": {
        "present": 1,
        "absent": 0,
        "yes": 1,
        "no": 0,
        "1": 1,
        "0": 0,
    },
    "htn": {
        "yes": 1,
        "no": 0,
        "true": 1,
        "false": 0,
        "1": 1,
        "0": 0,
    },
    "dm": {
        "yes": 1,
        "no": 0,
        "true": 1,
        "false": 0,
        "1": 1,
        "0": 0,
    },
    "cad": {
        "yes": 1,
        "no": 0,
        "true": 1,
        "false": 0,
        "1": 1,
        "0": 0,
    },
    "appet": {
        "poor": 1,
        "good": 0,
        "1": 1,
        "0": 0,
    },
    "pe": {
        "yes": 1,
        "no": 0,
        "present": 1,
        "absent": 0,
        "1": 1,
        "0": 0,
    },
    "ane": {
        "yes": 1,
        "no": 0,
        "true": 1,
        "false": 0,
        "1": 1,
        "0": 0,
    },
    "sex": {
        "male": 1,
        "m": 1,
        "female": 0,
        "f": 0,
        "1": 1,
        "0": 0,
        "2": 0,
    },
}


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    new_cols = []
    for i, col in enumerate(df.columns):
        cleaned = str(col).strip().lower()
        cleaned = re.sub(r"[^0-9a-zA-Z_]+", "_", cleaned)
        cleaned = re.sub(r"_+", "_", cleaned).strip("_")

        if not cleaned:
            cleaned = f"col_{i}"

        new_cols.append(cleaned)

    df.columns = new_cols
    return df


def replace_missing_markers(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df = df.replace(r"^\s*\?\s*$", np.nan, regex=True)
    df = df.replace(r"^\s*NA\s*$", np.nan, regex=True)
    df = df.replace(r"^\s*N/A\s*$", np.nan, regex=True)
    df = df.replace(r"^\s*$", np.nan, regex=True)

    return df


def _target_value(v):
    if pd.isna(v):
        return np.nan

    s = str(v).strip().lower()

    if s in {"", "nan", "none", "null"}:
        return np.nan

    if s in TARGET_POSITIVE:
        return 1

    if s in TARGET_NEGATIVE:
        return 0

    try:
        x = float(s)
        if x > 0.5:
            return 1
        elif x <= 0.5:
            return 0
    except Exception:
        return np.nan

    return np.nan


def coerce_target(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    if TARGET_COL not in df.columns:
        return df

    df[TARGET_COL] = df[TARGET_COL].map(_target_value)
    df = df.dropna(subset=[TARGET_COL])
    df[TARGET_COL] = df[TARGET_COL].astype(int)

    return df


def map_binary_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    for col, mapping in BINARY_MAPS.items():
        if col not in df.columns:
            continue

        s = df[col].astype(str).str.strip().str.lower()
        mapped = s.map(mapping)

        numeric = pd.to_numeric(df[col], errors="coerce")

        final = mapped.where(
            mapped.notna(),
            np.where(numeric.isin([0, 1]), numeric, np.nan),
        )

        df[col] = final

    return df


def coerce_numeric(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    for col in BASE_NUMERIC:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def drop_unneeded(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    drop_cols = [
        c
        for c in df.columns
        if c.lower() in {"id", "seqn", "index", "unnamed_0", "level_0"}
    ]

    df = df.drop(columns=drop_cols, errors="ignore")

    known = set(BASE_NUMERIC + BASE_CATEGORICAL + [TARGET_COL])
    present_known = [c for c in df.columns if c in known]

    df = df[present_known]

    feature_cols = [c for c in present_known if c != TARGET_COL]

    if feature_cols:
        df = df.dropna(how="all", subset=feature_cols)

    df = df.drop_duplicates()
    return df.reset_index(drop=True)


def clean_dataset(df: pd.DataFrame, dataset_name: str = None) -> pd.DataFrame:
    if df is None or len(df) == 0:
        return pd.DataFrame()

    df = normalize_columns(df)
    df = df.rename(columns=COLUMN_MAP)

    df = df.loc[:, ~df.columns.duplicated()]

    df = replace_missing_markers(df)
    df = coerce_target(df)
    df = map_binary_categoricals(df)
    df = coerce_numeric(df)
    df = drop_unneeded(df)

    return df