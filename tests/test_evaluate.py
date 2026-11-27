import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluate import (
    evaluate_predictions,
    metrics_to_dataframe,
    plot_confusion_matrix_heatmap,
)


def test_evaluate_predictions_known_values():
    y_true = [0, 0, 1, 1]
    y_pred = [0, 1, 1, 0]
    y_prob = [0.1, 0.6, 0.9, 0.3]

    metrics = evaluate_predictions(
        y_true, y_pred, y_prob, model_name="ToyModel", plot=False
    )

    assert metrics["tn"] == 1 and metrics["fp"] == 1
    assert metrics["fn"] == 1 and metrics["tp"] == 1
    assert np.isclose(metrics["accuracy"], 0.5)
    assert np.isclose(metrics["precision"], 0.5)
    assert np.isclose(metrics["recall"], 0.5)
    assert np.isclose(metrics["specificity"], 0.5)
    assert np.isclose(metrics["f1"], 0.5)
    assert np.isclose(metrics["roc_auc"], 0.75)


def test_2d_probabilities_and_no_prob_fallback():
    y_true = [0, 0, 1, 1]
    y_prob_2d = np.array([[0.9, 0.1], [0.4, 0.6], [0.1, 0.9], [0.7, 0.3]])

    m_2d = evaluate_predictions(y_true, y_prob=y_prob_2d, threshold=0.5, plot=False)
    m_hard = evaluate_predictions(y_true, y_pred=[0, 1, 1, 0], plot=False)

    assert m_2d["accuracy"] == m_hard["accuracy"]
    assert "roc_auc" not in metrics_to_dataframe(m_hard).columns


def test_confusion_matrix_plot_on_axes():
    fig, ax = plt.subplots()
    returned_ax = plot_confusion_matrix_heatmap([[10, 2], [3, 15]], ax=ax)
    assert returned_ax is ax
    plt.close(fig)


def run_demo(show_plots: bool = True):
    print("1. Running unit checks...")
    test_evaluate_predictions_known_values()
    test_2d_probabilities_and_no_prob_fallback()
    test_confusion_matrix_plot_on_axes()
    print("   All unit checks passed!\n")

    print("2. Evaluating sample models on data/processed/train.csv...")
    df = pd.read_csv(PROJECT_ROOT / "data/processed/train.csv")
    X = pd.get_dummies(df.drop(columns=["HeartDisease"]), drop_first=True)
    y = df["HeartDisease"]

    X_tr, X_val, y_tr, y_val = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    models = {
        "Logistic Regression": make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(max_iter=1000),
        ),
        "Random Forest": make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(random_state=42),
        ),
    }

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    results = []

    for ax, (name, model) in zip(axes, models.items()):
        model.fit(X_tr, y_tr)
        metrics = evaluate_predictions(
            y_true=y_val,
            y_pred=model.predict(X_val),
            y_prob=model.predict_proba(X_val),
            model_name=name,
            ax=ax,
        )
        results.append(metrics)

    summary_df = metrics_to_dataframe(results).round(4)
    print("\n=== Evaluation Metrics Table ===")
    print(summary_df.to_string())

    if show_plots:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    run_demo(show_plots=plt.get_backend().lower() != "agg")
