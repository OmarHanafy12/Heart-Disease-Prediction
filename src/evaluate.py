import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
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


# Calculate binary classification metrics from true labels and predictions/probabilities, and optionally plot the confusion matrix.
def evaluate_predictions(
    y_true,
    y_pred=None,
    y_prob=None,
    *,
    model_name: str = "Model",
    threshold: float = 0.5,
    plot: bool = True,
    **plot_kwargs,
) -> dict:
    if y_prob is not None:
        y_prob = np.asarray(y_prob, dtype=float)
        if y_prob.ndim == 2 and y_prob.shape[1] == 2:
            y_prob = y_prob[:, 1]
        if y_pred is None:
            y_pred = (y_prob >= threshold).astype(int)
    elif y_pred is None:
        raise ValueError("At least one of `y_pred` or `y_prob` must be provided.")

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = map(int, cm.ravel())

    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    specificity = recall_score(y_true, y_pred, pos_label=0, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    if y_prob is not None:
        roc_auc = roc_auc_score(y_true, y_prob)
        pr_auc = average_precision_score(y_true, y_prob)
        brier = brier_score_loss(y_true, y_prob)
        logloss = log_loss(y_true, y_prob, labels=[0, 1])
    else:
        roc_auc = pr_auc = brier = logloss = float("nan")

    metrics = {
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
        plot_confusion_matrix_heatmap(cm, metrics=metrics, **plot_kwargs)

    return metrics


# Plot a 2x2 confusion matrix using sklearn's ConfusionMatrixDisplay.
def plot_confusion_matrix_heatmap(
    cm,
    *,
    metrics: dict | None = None,
    cmap: str = "Blues",
    ax=None,
):
    created_fig = ax is None
    disp = ConfusionMatrixDisplay(
        confusion_matrix=np.asarray(cm, dtype=int),
        display_labels=("No Disease (0)", "Heart Disease (1)"),
    ).plot(ax=ax, cmap=cmap, values_format="d")
    disp.ax_.grid(False)

    title = (metrics or {}).get("model", "Model")
    if metrics is not None:
        parts = [
            f"Acc: {metrics['accuracy']:.3f}",
            f"Recall: {metrics['recall']:.3f}",
            f"F1: {metrics['f1']:.3f}",
        ]
        if not np.isnan(metrics.get("roc_auc", float("nan"))):
            parts.append(f"AUC: {metrics['roc_auc']:.3f}")
        title = f"{title}\n{'  |  '.join(parts)}"
    disp.ax_.set_title(title)

    if created_fig:
        plt.show()

    return disp.ax_


# Convert one or more metric dictionaries from evaluate_predictions into a pandas DataFrame.
def metrics_to_dataframe(results: dict | list[dict]) -> pd.DataFrame:
    df = pd.DataFrame([results] if isinstance(results, dict) else results)
    if "model" in df.columns:
        df = df.set_index("model")
    return df.dropna(axis=1, how="all")
