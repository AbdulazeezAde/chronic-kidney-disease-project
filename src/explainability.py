from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import shap
from scipy import sparse


def _select_positive_class(shap_values):
    if isinstance(shap_values, list):
        return shap_values[1] if len(shap_values) > 1 else shap_values[0]

    arr = np.asarray(shap_values)

    if arr.ndim == 3:
        return arr[:, :, 1] if arr.shape[2] > 1 else arr[:, :, 0]

    return arr


def _select_expected_value(expected):
    if isinstance(expected, (list, tuple)):
        return expected[1] if len(expected) > 1 else expected[0]

    arr = np.asarray(expected)

    if arr.ndim == 0:
        return arr.item()

    return arr[1] if arr.size > 1 else arr[0]


def transform_for_shap(pipe, X):
    pre = pipe.named_steps["preprocessor"]

    X_trans = pre.transform(X)

    if sparse.issparse(X_trans):
        X_arr = X_trans.toarray()
    else:
        X_arr = np.asarray(X_trans)

    try:
        feature_names = np.asarray(pre.get_feature_names_out()).astype(str)
    except Exception:
        feature_names = np.array(
            [f"feature_{i}" for i in range(X_arr.shape[1])]
        )

    if len(feature_names) != X_arr.shape[1]:
        feature_names = np.array(
            [f"feature_{i}" for i in range(X_arr.shape[1])]
        )

    feature_names = np.array(
        [
            n.replace("num__", "").replace("cat__", "")
            for n in feature_names
        ]
    )

    return X_arr, feature_names


def explain_model(
    pipe,
    X,
    output_dir,
    model_name="model",
    max_display=20,
    n_local=2,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    X_arr, feature_names = transform_for_shap(pipe, X)

    if X_arr.shape[0] == 0:
        return {}

    model = pipe.named_steps["model"]

    explainer = shap.TreeExplainer(model)
    shap_values = _select_positive_class(explainer.shap_values(X_arr))

    plt.figure(figsize=(10, 8))
    shap.summary_plot(
        shap_values,
        X_arr,
        feature_names=feature_names,
        plot_type="bar",
        max_display=max_display,
        show=False,
    )
    plt.tight_layout()
    plt.savefig(
        output_dir / f"{model_name}_shap_bar.png",
        dpi=200,
        bbox_inches="tight",
    )
    plt.close()

    plt.figure(figsize=(10, 8))
    shap.summary_plot(
        shap_values,
        X_arr,
        feature_names=feature_names,
        max_display=max_display,
        show=False,
    )
    plt.tight_layout()
    plt.savefig(
        output_dir / f"{model_name}_shap_beeswarm.png",
        dpi=200,
        bbox_inches="tight",
    )
    plt.close()

    if n_local > 0:
        probs = pipe.predict_proba(X)[:, 1]

        indices = []

        if len(probs) > 0:
            indices = [
                int(np.argmax(probs)),
                int(np.argmin(probs)),
            ]
            indices = list(dict.fromkeys(indices))[:n_local]

        expected = _select_expected_value(explainer.expected_value)

        for i in indices:
            explanation = shap.Explanation(
                values=shap_values[i],
                base_values=float(expected),
                data=X_arr[i],
                feature_names=feature_names,
            )

            try:
                plt.figure(figsize=(10, 6))
                shap.plots.waterfall(explanation, show=False)
                plt.tight_layout()
                plt.savefig(
                    output_dir / f"{model_name}_shap_local_{i}.png",
                    dpi=200,
                    bbox_inches="tight",
                )
                plt.close()
            except Exception:
                try:
                    plt.figure(figsize=(10, 6))
                    shap.force_plot(
                        float(expected),
                        shap_values[i],
                        X_arr[i],
                        feature_names=feature_names,
                        matplotlib=True,
                        show=False,
                    )
                    plt.tight_layout()
                    plt.savefig(
                        output_dir / f"{model_name}_shap_local_{i}.png",
                        dpi=200,
                        bbox_inches="tight",
                    )
                    plt.close()
                except Exception:
                    pass

    importance = np.abs(shap_values).mean(axis=0)

    return dict(zip(feature_names.tolist(), importance.tolist()))