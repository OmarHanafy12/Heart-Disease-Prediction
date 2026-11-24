from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from numpy.typing import ArrayLike, NDArray
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    log_loss,
    roc_auc_score,
)

DEFAULT_CLASS_NAMES: tuple[str, str] = ("No Disease (0)", "Heart Disease (1)")


# Convert a single NumPy/scikit-learn metric value into a Python float.
def _to_float(value: object) -> float:
    return float(np.asarray(value, dtype=float).item())


# Calculate binary classification metrics from true labels and predictions/probabilities, and optionally plot the confusion matrix.
def evaluate_predictions(
    y_true: ArrayLike,
    y_pred: ArrayLike | None = None,
    y_prob: ArrayLike | None = None,
    *,
    model_name: str = "Model",
    threshold: float = 0.5,
    class_names: Sequence[str] = DEFAULT_CLASS_NAMES,
    plot: bool = True,
    show: bool = True,
    ax: Axes | None = None,
    figsize: tuple[float, float] = (6.4, 5.2),
    cmap: str = "Blues",
    cbar: bool = True,
) -> dict[str, Any]:
    if y_pred is None and y_prob is None:
        raise ValueError("At least one of `y_pred` or `y_prob` must be provided.")

    y_true_arr: NDArray[np.int64] = np.asarray(y_true, dtype=np.int64).ravel()

    prob_arr: NDArray[np.float64] | None = None
    if y_prob is not None:
        raw_prob = np.asarray(y_prob, dtype=np.float64)
        if raw_prob.ndim == 2:
            if raw_prob.shape[1] != 2:
                raise ValueError(
                    f"Expected 2-column probability matrix for binary classification, got shape {raw_prob.shape}."
                )
            raw_prob = raw_prob[:, 1]
        prob_arr = raw_prob.ravel()
        if prob_arr.shape[0] != y_true_arr.shape[0]:
            raise ValueError(
                f"`y_prob` length ({prob_arr.shape[0]}) does not match `y_true` length ({y_true_arr.shape[0]})."
            )

    if y_pred is not None:
        y_pred_arr: NDArray[np.int64] = np.asarray(y_pred, dtype=np.int64).ravel()
        if y_pred_arr.shape[0] != y_true_arr.shape[0]:
            raise ValueError(
                f"`y_pred` length ({y_pred_arr.shape[0]}) does not match `y_true` length ({y_true_arr.shape[0]})."
            )
    elif prob_arr is not None:
        y_pred_arr = (prob_arr >= threshold).astype(np.int64)
    else:
        raise ValueError("At least one of `y_pred` or `y_prob` must be provided.")

    cm: NDArray[np.int64] = np.asarray(
        confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1]), dtype=np.int64
    )
    tn, fp, fn, tp = (int(v) for v in cm.ravel())
    total = tn + fp + fn + tp

    accuracy = (tn + tp) / total if total > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    denom_f1 = 2 * tp + fp + fn
    f1 = (2.0 * tp) / denom_f1 if denom_f1 > 0 else 0.0

    if prob_arr is not None:
        clipped_prob = np.clip(prob_arr, 1e-15, 1.0 - 1e-15)
        roc_auc = _to_float(roc_auc_score(y_true_arr, prob_arr))
        pr_auc = _to_float(average_precision_score(y_true_arr, prob_arr))
        brier = _to_float(brier_score_loss(y_true_arr, prob_arr))
        logloss = _to_float(log_loss(y_true_arr, clipped_prob, labels=[0, 1]))
    else:
        roc_auc = float("nan")
        pr_auc = float("nan")
        brier = float("nan")
        logloss = float("nan")

    metrics: dict[str, Any] = {
        "model": model_name,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "brier_score": brier,
        "log_loss": logloss,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }

    if plot:
        plot_confusion_matrix_heatmap(
            cm=cm,
            metrics=metrics,
            model_name=model_name,
            class_names=class_names,
            ax=ax,
            figsize=figsize,
            cmap=cmap,
            cbar=cbar,
            show=show,
        )

    return metrics


# Plot a 2x2 confusion matrix heatmap showing cell counts, row percentages, and key metrics.
def plot_confusion_matrix_heatmap(
    cm: ArrayLike,
    *,
    metrics: Mapping[str, Any] | None = None,
    model_name: str = "Model",
    class_names: Sequence[str] = DEFAULT_CLASS_NAMES,
    ax: Axes | None = None,
    figsize: tuple[float, float] = (6.4, 5.2),
    cmap: str = "Blues",
    cbar: bool = True,
    show: bool = True,
) -> Axes:
    cm_arr: NDArray[np.int64] = np.asarray(cm, dtype=np.int64)
    if cm_arr.shape != (2, 2):
        raise ValueError(f"Expected 2x2 confusion matrix, got shape {cm_arr.shape}.")

    created_fig: Figure | None = None
    if ax is None:
        created_fig, target_ax = plt.subplots(figsize=figsize, layout="constrained")
    else:
        target_ax = ax

    vmax = max(int(cm_arr.max()), 1)
    labels = list(class_names)

    sns.heatmap(
        cm_arr,
        annot=False,
        cmap=cmap,
        vmin=0,
        vmax=vmax,
        cbar=cbar,
        cbar_kws={"shrink": 0.72, "pad": 0.06, "aspect": 18} if cbar else None,
        square=True,
        linewidths=2.0,
        linecolor="white",
        xticklabels=labels,
        yticklabels=labels,
        ax=target_ax,
    )

    tags = (("TN", "FP"), ("FN", "TP"))
    row_sums = cm_arr.sum(axis=1, keepdims=True)
    row_pcts = np.divide(
        cm_arr,
        row_sums,
        out=np.zeros_like(cm_arr, dtype=np.float64),
        where=row_sums != 0,
    )

    colormap = plt.get_cmap(cmap)
    for i in range(2):
        for j in range(2):
            count = int(cm_arr[i, j])
            pct = float(row_pcts[i, j]) * 100.0
            rgba = colormap(count / vmax)
            luminance = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
            text_color = "white" if luminance < 0.52 else "#1f2937"

            target_ax.text(
                j + 0.5,
                i + 0.5,
                f"{tags[i][j]}\n{count:,}\n({pct:.1f}%)",
                ha="center",
                va="center",
                color=text_color,
                fontsize=11,
                fontweight="bold",
                linespacing=1.35,
            )

    for spine in target_ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#cbd5e1")
        spine.set_linewidth(1.0)

    subtitle = ""
    if metrics is not None:
        parts = [
            f"Acc: {float(metrics['accuracy']):.3f}",
            f"Recall: {float(metrics['recall']):.3f}",
            f"F1: {float(metrics['f1']):.3f}",
        ]
        roc_val = float(metrics.get("roc_auc", float("nan")))
        if not np.isnan(roc_val):
            parts.append(f"AUC: {roc_val:.3f}")
        subtitle = "  |  ".join(parts)

    if created_fig is not None:
        created_fig.suptitle(model_name, fontsize=12, fontweight="bold")
        if subtitle:
            target_ax.set_title(subtitle, fontsize=9.5, color="#374151", pad=12)
    else:
        full_title = f"{model_name}\n{subtitle}" if subtitle else model_name
        target_ax.set_title(full_title, fontsize=10.5, fontweight="bold", pad=12)

    target_ax.set_xlabel("Predicted Label", fontsize=10.5, labelpad=8)
    target_ax.set_ylabel("Actual Label", fontsize=10.5, labelpad=8)
    target_ax.tick_params(axis="x", labelsize=10)
    target_ax.tick_params(axis="y", rotation=0, labelsize=10)
    target_ax.grid(False)

    if created_fig is not None and show:
        plt.show()

    return target_ax


# Convert one or more metric dictionaries from evaluate_predictions into a pandas DataFrame.
def metrics_to_dataframe(
    results: Mapping[str, Any] | Sequence[Mapping[str, Any]],
) -> pd.DataFrame:
    rows = [dict(results)] if isinstance(results, Mapping) else [dict(r) for r in results]
    df = pd.DataFrame(rows)
    if "model" in df.columns:
        df = df.set_index("model")
    return df.dropna(axis=1, how="all")
