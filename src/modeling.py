import json

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from .config import RANDOM_STATE


MODEL_NAMES = ["logistic_regression", "xgboost", "random_forest"]

def _onehot():
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=True)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=True)


def _clean(obj):
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}

    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]

    if isinstance(obj, np.integer):
        return int(obj)

    if isinstance(obj, np.bool_):
        return bool(obj)

    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if np.isfinite(val) else None

    return obj


def specificity_score(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    if (tn + fp) == 0:
        return np.nan

    return tn / (tn + fp)


def make_preprocessor(numeric_features, categorical_features, scale_numeric=False):
    transformers = []

    if numeric_features:
        numeric_steps = [
            (
                "imputer",
                SimpleImputer(strategy="median", add_indicator=True),
            )
        ]

        # Logistic Regression benefits from scaling.
        # Tree models usually do not need it.
        if scale_numeric:
            numeric_steps.append(("scaler", StandardScaler()))

        numeric_pipeline = Pipeline(numeric_steps)
        transformers.append(("num", numeric_pipeline, numeric_features))

    if categorical_features:
        categorical_pipeline = Pipeline(
            [
                (
                    "imputer",
                    SimpleImputer(strategy="most_frequent"),
                ),
                ("onehot", _onehot()),
            ]
        )
        transformers.append(("cat", categorical_pipeline, categorical_features))

    if not transformers:
        preprocessor = ColumnTransformer(
            transformers=[],
            remainder="passthrough",
        )
    else:
        preprocessor = ColumnTransformer(
            transformers=transformers,
            remainder="drop",
        )

    return preprocessor


def make_model(name, scale_pos_weight=None, random_state=RANDOM_STATE):
    name = name.lower()

    if name == "logistic_regression":
        return LogisticRegression(
            C=1.0,
            max_iter=2000,
            class_weight="balanced",
            random_state=random_state
        )

    if name == "xgboost":
        params = dict(
            n_estimators=400,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_lambda=1.0,
            random_state=random_state,
            n_jobs=-1,
            eval_metric="logloss",
            tree_method="hist",
        )

        if scale_pos_weight is not None:
            params["scale_pos_weight"] = scale_pos_weight

        return XGBClassifier(**params)

    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=400,
            max_depth=12,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        )

    raise ValueError(f"Unknown model name: {name}")


def build_pipeline(
    name,
    numeric_features,
    categorical_features,
    scale_pos_weight=None,
    random_state=RANDOM_STATE,
    scale_numeric=None):

    name_lower = name.lower()

    if scale_numeric is None:
        scale_numeric = name_lower == "logistic_regression"

    preprocessor = make_preprocessor(numeric_features, categorical_features, scale_numeric=scale_numeric)
    model = make_model(
        name=name_lower,
        scale_pos_weight=scale_pos_weight,
        random_state=random_state,
    )

    return Pipeline(
        [
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )


def optimal_threshold(y_true, y_prob):
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)

    if len(np.unique(y_true)) < 2:
        return 0.5

    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    j = tpr - fpr

    finite = np.isfinite(j) & np.isfinite(thresholds)

    if not finite.any():
        return 0.5

    finite_idx = np.where(finite)[0]
    best = finite_idx[np.argmax(j[finite])]

    return float(thresholds[best])


def calculate_test_metrics(y_true, y_prob, threshold=0.5):
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)

    y_pred = (y_prob >= threshold).astype(int)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    spec = specificity_score(y_true, y_pred)

    metrics = {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "sensitivity": float(
            recall_score(y_true, y_pred, zero_division=0)
        ),
        "specificity": float(spec) if np.isfinite(spec) else None,
        "precision": float(
            precision_score(y_true, y_pred, zero_division=0)
        ),
        "f1": float(
            f1_score(y_true, y_pred, zero_division=0)
        ),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "roc_auc": None,
        "pr_auc": None,
    }

    if len(np.unique(y_true)) > 1:
        try:
            metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob))
        except Exception:
            metrics["roc_auc"] = None

        try:
            metrics["pr_auc"] = float(
                average_precision_score(y_true, y_prob)
            )
        except Exception:
            metrics["pr_auc"] = None

    return metrics


def train_and_evaluate(
    X_train,
    y_train,
    X_test,
    y_test,
    numeric_features,
    categorical_features,
    paths=None,
    model_names=None,
    random_state=RANDOM_STATE,
):
    model_names = model_names or MODEL_NAMES

    if len(numeric_features) + len(categorical_features) == 0:
        raise ValueError("No features available for modeling.")

    y_train_arr = np.asarray(y_train).astype(int)

    pos = int(np.sum(y_train_arr == 1))
    neg = int(np.sum(y_train_arr == 0))

    scale_pos_weight = neg / pos if pos > 0 else 1.0

    min_class = min(pos, neg)

    if min_class >= 2:
        n_splits = min(5, min_class)
        cv = RepeatedStratifiedKFold(
            n_splits=5,
            n_repeats=3,
            random_state=random_state,
        )
    else:
        cv = None

    scoring = {
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
        "sensitivity": make_scorer(recall_score, zero_division=0),
        "specificity": make_scorer(specificity_score),
        "f1": make_scorer(f1_score, zero_division=0),
    }

    results = {}

    for name in model_names:
        pipeline = build_pipeline(
            name=name,
            numeric_features=numeric_features,
            categorical_features=categorical_features,
            scale_pos_weight=scale_pos_weight,
            random_state=random_state,
        )

        cv_metrics = {}

        if cv is not None:
            try:
                cv_res = cross_validate(
                    pipeline,
                    X_train,
                    y_train,
                    cv=cv,
                    scoring=scoring,
                    n_jobs=-1,
                    error_score=np.nan,
                )

                for k, v in cv_res.items():
                    if k.startswith("test_"):
                        metric_name = k.replace("test_", "")
                        cv_metrics[metric_name] = float(np.nanmean(v))

            except Exception as e:
                cv_metrics = {"error": str(e)}
        else:
            cv_metrics = {"note": "CV skipped because class count is too small."}

        fit_error = None

        try:
            pipeline.fit(X_train, y_train)
        except Exception as e:
            fit_error = str(e)

        if fit_error is not None:
            results[name] = {
                "cv": cv_metrics,
                "error": fit_error,
            }
            continue

        y_prob = pipeline.predict_proba(X_test)[:, 1]

        threshold = optimal_threshold(y_test, y_prob)

        test_default = calculate_test_metrics(
            y_test,
            y_prob,
            threshold=0.5,
        )

        test_opt = calculate_test_metrics(
            y_test,
            y_prob,
            threshold=threshold,
        )

        results[name] = {
            "pipeline": pipeline,
            "cv": cv_metrics,
            "test_0.5": test_default,
            "test_opt": test_opt,
        }

        if paths is not None:
            paths.models.mkdir(parents=True, exist_ok=True)
            joblib.dump(pipeline, paths.models / f"{name}.joblib")

    return results


def save_results(results, paths):
    paths.metrics.mkdir(parents=True, exist_ok=True)

    out = {}

    for name, res in results.items():
        out[name] = {
            k: v for k, v in res.items() if k != "pipeline"
        }

    clean_out = _clean(out)

    out_path = paths.metrics / "model_metrics.json"
    out_path.write_text(json.dumps(clean_out, indent=2))


def best_model_name(results, metric_group="test_opt", metric="roc_auc"):
    best = None
    best_val = -np.inf

    for name, res in results.items():
        val = res.get(metric_group, {}).get(metric)

        if val is None:
            continue

        try:
            val = float(val)
        except Exception:
            continue

        if val > best_val:
            best_val = val
            best = name

    return best