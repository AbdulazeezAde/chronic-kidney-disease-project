import logging
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import RANDOM_STATE, TARGET_COL, PathConfig
from src.explainability import explain_model
from src.feature_engineering import get_feature_columns
from src.modeling import (
    best_model_name,
    save_results,
    train_and_evaluate,
)

from sklearn.metrics import roc_auc_score

def get_bootstrap_ci(y_true, y_prob, n_bootstraps=1000, seed=42):
    rng = np.random.RandomState(seed)
    aucs = []
    for _ in range(n_bootstraps):
        idx = rng.randint(0, len(y_true), len(y_true))
        if len(np.unique(y_true[idx])) < 2: continue
        aucs.append(roc_auc_score(y_true[idx], y_prob[idx]))
    if not aucs: return (0.0, 0.0)
    return (np.percentile(aucs, 2.5), np.percentile(aucs, 97.5))
# ============================================================
# CONFIG
# ============================================================

# Start with Logistic Regression baseline only.
# Later, change this to:
# MODELS_TO_RUN = ["logistic_regression", "xgboost", "lightgbm", "random_forest"]
MODELS_TO_RUN = ["logistic_regression", "xgboost", "random_forest"]

# If None, use all processed datasets except EXTERNAL_DATASET.
# If you want only Kaggle, set:
# TRAIN_DATASETS = ["kaggle"]
TRAIN_DATASETS = ["nhanes"]
EXTERNAL_DATASET = None

# Remove features that have very few non-missing values in training data.
MIN_NON_NULL = 20

# SHAP works directly for tree-based models.
TREE_MODELS = {"xgboost", "random_forest"}


# ============================================================
# DATA LOADING
# ============================================================

def get_dataset_name(file_path: Path, df: pd.DataFrame) -> str:
    if "dataset" in df.columns and len(df) > 0:
        return str(df["dataset"].iloc[0])

    return file_path.stem.replace("_processed", "")


def load_processed_combined(
    paths: PathConfig,
    include_datasets=None,
    exclude_dataset=None,
) -> pd.DataFrame:
    dfs = []

    for f in sorted(paths.processed.glob("*_processed.csv")):
        if f.name == "dataset_summary.csv":
            continue

        df = pd.read_csv(f)

        if df.empty:
            continue

        dataset_name = get_dataset_name(f, df)

        if exclude_dataset and dataset_name == exclude_dataset:
            logging.info(f"Skipping dataset '{dataset_name}' because it is reserved for external validation.")
            continue

        if include_datasets is not None and dataset_name not in include_datasets:
            logging.info(f"Skipping dataset '{dataset_name}' because it is not in TRAIN_DATASETS.")
            continue

        df = df.drop(columns=["dataset", "Unnamed: 0"], errors="ignore")

        if TARGET_COL in df.columns:
            dfs.append(df)
            logging.info(f"Loaded training dataset: {dataset_name} | shape={df.shape}")

    if not dfs:
        raise FileNotFoundError(
            "No processed training datasets found. Run scripts/prepare_data.py first."
        )

    combined = pd.concat(dfs, ignore_index=True)
    combined = combined.replace([np.inf, -np.inf], np.nan)
    combined = combined.dropna(subset=[TARGET_COL])
    combined[TARGET_COL] = combined[TARGET_COL].astype(int)

    return combined


# ============================================================
# MAIN
# ============================================================

def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )

    paths = PathConfig()
    paths.make_dirs()

    df = load_processed_combined(
        paths=paths,
        include_datasets=TRAIN_DATASETS,
        exclude_dataset=EXTERNAL_DATASET,
    )

    df = df.sample(frac=1.0, random_state=RANDOM_STATE).reset_index(drop=True)

    if df[TARGET_COL].nunique() < 2:
        raise ValueError("Target has only one class. Cannot train models.")

    logging.info(f"Training data shape: {df.shape}")
    logging.info(f"Target distribution: {df[TARGET_COL].value_counts().to_dict()}")

    y = df[TARGET_COL]
    X = df.drop(columns=[TARGET_COL])

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    numeric_features, categorical_features = get_feature_columns(X_train)

    numeric_features = [
        c for c in numeric_features
        if X_train[c].notna().sum() >= MIN_NON_NULL
    ]

    categorical_features = [
        c for c in categorical_features
        if X_train[c].notna().sum() >= MIN_NON_NULL
    ]

    if not numeric_features and not categorical_features:
        raise ValueError(
            "No usable features remain after filtering low-information columns."
        )

    feature_cols = numeric_features + categorical_features

    X_train = X_train[feature_cols]
    X_test = X_test[feature_cols]

    logging.info(f"Train shape: {X_train.shape}")
    logging.info(f"Test shape: {X_test.shape}")
    logging.info(f"Numeric features: {len(numeric_features)}")
    logging.info(f"Categorical features: {len(categorical_features)}")
    logging.info(f"Models to run: {MODELS_TO_RUN}")

    results = train_and_evaluate(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        paths=paths,
        model_names=MODELS_TO_RUN,
        random_state=RANDOM_STATE,
    )

    # Print errors if models fail
    for name, res in results.items():
        if "error" in res:
            logging.error(f"{name} fit failed:")
            logging.error(res["error"])

        cv = res.get("cv") or {}
        if isinstance(cv, dict) and "error" in cv:
            logging.error(f"{name} CV failed:")
            logging.error(cv["error"][:3000])

    # Print test metrics
        # Print test metrics WITH 95% Confidence Intervals
    for name, res in results.items():
        if "pipeline" not in res:
            continue
            
        pipe = res["pipeline"]
        try:
            y_prob = pipe.predict_proba(X_test)[:, 1]
            ci_low, ci_high = get_bootstrap_ci(y_test, y_prob)
            
            logging.info(f"\n{'='*40}")
            logging.info(f" MODEL: {name.upper()}")
            logging.info(f"{'='*40}")
            
            if "cv" in res and "roc_auc" in res["cv"]:
                logging.info(f"  Repeated CV ROC-AUC: {res['cv']['roc_auc']:.3f}")
                
            if "test_opt" in res:
                base_auc = res['test_opt'].get('roc_auc', 0)
                logging.info(f"  Test ROC-AUC:        {base_auc:.3f} (95% CI: {ci_low:.3f} - {ci_high:.3f})")
                logging.info(f"  Sensitivity:         {res['test_opt'].get('sensitivity', 0):.3f}")
                logging.info(f"  Specificity:         {res['test_opt'].get('specificity', 0):.3f}")
                logging.info(f"  Threshold:           {res['test_opt'].get('threshold', 0):.3f}")
        except Exception as e:
            logging.warning(f"Could not calculate CI for {name}: {e}")

    save_results(results, paths)

    best = best_model_name(results)

    if best is None:
        logging.error("No model trained successfully. Check the errors above.")
        return

    logging.info(f"Best model by test ROC-AUC: {best}")

    # SHAP explanations only for tree-based models
    sample_size = min(300, len(X_train))

    if sample_size > 0:
        X_explain = X_train.sample(sample_size, random_state=RANDOM_STATE)

        for name, res in results.items():
            if name not in TREE_MODELS:
                logging.info(f"Skipping SHAP for {name}. SHAP TreeExplainer is for tree-based models.")
                continue

            if "pipeline" not in res:
                logging.warning(f"Skipping SHAP for {name} because training failed.")
                continue

            try:
                explain_model(
                    pipe=res["pipeline"],
                    X=X_explain,
                    output_dir=paths.figures,
                    model_name=name,
                    max_display=20,
                    n_local=2,
                )
                logging.info(f"Saved SHAP plots for {name}")
            except Exception as e:
                logging.warning(f"SHAP failed for {name}: {e}")


if __name__ == "__main__":
    main()