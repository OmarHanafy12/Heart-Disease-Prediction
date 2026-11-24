from __future__ import annotations

from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

DEFAULT_CLASS_NAMES: tuple[str, str] = ("No Disease (0)", "Heart Disease (1)")


def evaluate_predictions(
    y_true: Sequence[int] | np.ndarray | pd.Series,
    y_pred: Sequence[int] | np.ndarray | pd.Series | None = None,
    y_prob: Sequence[float] | np.ndarray | pd.Series | None = None,
    *,
    model_name: str = "Model",
    threshold: float = 0.5,
    class_names: Sequence[str] = DEFAULT_CLASS_NAMES,
    plot: bool = True,
    show: bool = True,
    ax: plt.Axes | None = None,
    figsize: tuple[float, float] = (6.0, 5.0),
    cmap: str = "Blues",
    cbar: bool = True,
) -> dict[str, Any]:
    if y_pred is None and y_prob is None:
        raise ValueError("At least one of `y_pred` or `y_prob` must be provided.")

    y_true_arr = np.asarray(y_true, dtype=int).ravel()

    prob_arr: np.ndarray | None = None
    if y_prob is not None:
        prob_arr = np.asarray(y_prob, dtype=float)
        if prob_arr.ndim == 2:
            if prob_arr.shape[1] != 2:
                raise ValueError(
                    f"Expected 2-column probability matrix for binary classification, got shape {prob_arr.shape}."
                )
            prob_arr = prob_arr[:, 1]
        prob_arr = prob_arr.ravel()
        if prob_arr.shape[0] != y_true_arr.shape[0]:
            raise ValueError(
                f"`y_prob` length ({prob_arr.shape[0]}) does not match `y_true` length ({y_true_arr.shape[0]})."
            )

    if y_pred is None:
        assert prob_arr is not None
        y_pred_arr = (prob_arr >= threshold).astype(int)
    else:
        y_pred_arr = np.asarray(y_pred, dtype=int).ravel()
        if y_pred_arr.shape[0] != y_true_arr.shape[0]:
            raise ValueError(
                f"`y_pred` length ({y_pred_arr.shape[0]}) does not match `y_true` length ({y_true_arr.shape[0]})."
            )

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())

    accuracy = float(accuracy_score(y_true_arr, y_pred_arr))
    precision = float(precision_score(y_true_arr, y_pred_arr, zero_division=0))
    recall = float(recall_score(y_true_arr, y_pred_arr, zero_division=0))
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    f1 = float(f1_score(y_true_arr, y_pred_arr, zero_division=0))

    metrics: dict[str, Any] = {
        "model": model_name,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "roc_auc": float(roc_auc_score(y_true_arr, prob_arr)) if prob_arr is not None else np.nan,
        "pr_auc": float(average_precision_score(y_true_arr, prob_arr)) if prob_arr is not None else np.nan,
        "brier_score": float(brier_score_loss(y_true_arr, prob_arr)) if prob_arr is not None else np.nan,
        "log_loss": float(log_loss(y_true_arr, prob_arr, labels=[0, 1])) if prob_arr is not None else np.nan,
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


def plot_confusion_matrix_heatmap(
    cm: np.ndarray,
    *,
    metrics: dict[str, Any] | None = None,
    model_name: str = "Model",
    class_names: Sequence[str] = DEFAULT_CLASS_NAMES,
    ax: plt.Axes | None = None,
    figsize: tuple[float, float] = (6.0, 5.0),
    cmap: str = "Blues",
    cbar: bool = True,
    show: bool = True,
) -> plt.Axes:
    """Render an annotated 2x2 confusion-matrix heatmap."""
    created_fig = ax is None
    if created_fig:
        _, ax = plt.subplots(figsize=figsize)
    assert ax is not None

    tags = (("TN", "FP"), ("FN", "TP"))
    row_sums = cm.sum(axis=1, keepdims=True)
    row_pcts = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0)

    annot = np.empty((2, 2), dtype=object)
    for i in range(2):
        for j in range(2):
            annot[i, j] = f"{tags[i][j]}: {cm[i, j]:,}\n({row_pcts[i, j]:.1%} of actual)"

    sns.heatmap(
        cm,
        annot=annot,
        fmt="",
        cmap=cmap,
        cbar=cbar,
        square=True,
        linewidths=1.5,
        linecolor="white",
        xticklabels=class_names,
        yticklabels=class_names,
        annot_kws={"size": 11, "weight": "bold"},
        ax=ax,
    )

    subtitle = ""
    if metrics is not None:
        parts = [
            f"Acc: {metrics['accuracy']:.3f}",
            f"Recall: {metrics['recall']:.3f}",
            f"F1: {metrics['f1']:.3f}",
        ]
        if not np.isnan(metrics.get("roc_auc", np.nan)):
            parts.append(f"ROC-AUC: {metrics['roc_auc']:.3f}")
        subtitle = "\n" + " | ".join(parts)

    ax.set_title(f"{model_name} — Confusion Matrix{subtitle}", fontsize=12, pad=12)
    ax.set_xlabel("Predicted Label", fontsize=11, labelpad=8)
    ax.set_ylabel("Actual Label", fontsize=11, labelpad=8)
    ax.tick_params(axis="y", rotation=0)
    ax.grid(False)

    if created_fig and show:
        plt.tight_layout()
        plt.show()

    return ax


def metrics_to_dataframe(results: dict[str, Any] | Sequence[dict[str, Any]]) -> pd.DataFrame:
    rows = [results] if isinstance(results, dict) else list(results)
    df = pd.DataFrame(rows)
    if "model" in df.columns:
        df = df.set_index("model")
    return df.dropna(axis=1, how="all")