import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data import load_processed_data
from src.features import build_preprocessor
from src.train import rank_experiments, run_cv_experiment


def _make_toy_xy(n_rows: int = 40) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(0)
    X = pd.DataFrame(
        {
            "Age": rng.integers(35, 75, size=n_rows),
            "Sex": rng.choice(["M", "F"], size=n_rows),
            "ChestPainType": rng.choice(["ASY", "NAP", "ATA", "TA"], size=n_rows),
            "RestingBP": rng.integers(105, 165, size=n_rows).astype(float),
            "Cholesterol": np.where(np.arange(n_rows) < 6, np.nan, rng.integers(170, 310, size=n_rows).astype(float)),
            "FastingBS": rng.choice([0, 1], size=n_rows),
            "RestingECG": rng.choice(["Normal", "ST", "LVH"], size=n_rows),
            "MaxHR": rng.integers(95, 185, size=n_rows),
            "ExerciseAngina": rng.choice(["Y", "N"], size=n_rows),
            "Oldpeak": np.round(rng.uniform(0.0, 3.0, size=n_rows), 1),
            "ST_Slope": rng.choice(["Up", "Flat", "Down"], size=n_rows),
            "Cholesterol_missing": np.where(np.arange(n_rows) < 6, 1, 0),
        }
    )
    y = pd.Series(np.tile([0, 1], n_rows // 2), name="HeartDisease")
    return X, y


def test_run_cv_experiment_modes_and_custom_preprocessor():
    X, y = _make_toy_xy(40)
    cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)

    m_scaled = run_cv_experiment(
        LogisticRegression(max_iter=500, random_state=42),
        X,
        y,
        cv,
        model_name="ToyLR",
        preprocessor="scaled",
        plot=False,
    )
    m_custom = run_cv_experiment(
        RandomForestClassifier(n_estimators=20, random_state=42),
        X,
        y,
        cv,
        model_name="ToyRF",
        preprocessor=build_preprocessor("rf", use_cholesterol=False),
        plot=False,
    )

    for m in (m_scaled, m_custom):
        assert 0.0 <= m["roc_auc"] <= 1.0
        assert isinstance(m["fold_auc_mean"], float)
        assert isinstance(m["fold_auc_std"], float)
        assert m["tn"] + m["fp"] + m["fn"] + m["tp"] == len(y)


def test_rank_experiments_list_and_dict_inputs():
    r_low = {"model": "ModelA", "roc_auc": 0.85, "f1": 0.82, "recall": 0.80}
    r_tie_1 = {"model": "ModelB", "roc_auc": 0.91, "f1": 0.84, "recall": 0.83}
    r_tie_2 = {"model": "ModelC", "roc_auc": 0.91, "f1": 0.88, "recall": 0.85}

    ranked_from_list = rank_experiments([r_low, r_tie_1, r_tie_2])
    ranked_from_dict = rank_experiments({"a": r_low, "b": r_tie_1, "c": r_tie_2})

    assert list(ranked_from_list.index) == ["ModelC", "ModelB", "ModelA"]
    assert list(ranked_from_list["rank"]) == [1, 2, 3]
    assert ranked_from_list.equals(ranked_from_dict)


def run_demo(show_plots: bool = True):
    print("1. Running unit checks...")
    test_run_cv_experiment_modes_and_custom_preprocessor()
    test_rank_experiments_list_and_dict_inputs()
    print("   All unit checks passed!\n")

    print("2. Running sample 5-fold CV experiments on data/processed/train.csv...")
    X_train, y_train, cv_split = load_processed_data()

    specs = [
        ("Logistic Regression", LogisticRegression(max_iter=1000, random_state=42), "scaled", "Blues"),
        ("Random Forest", RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42), "rf", "Greens"),
        (
            "XGBoost",
            XGBClassifier(n_estimators=100, learning_rate=0.05, max_depth=3, eval_metric="logloss", random_state=42, n_jobs=1),
            "xgb",
            "Oranges",
        ),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), layout="constrained")
    results = []
    for ax, (name, est, prep_mode, cmap) in zip(axes, specs):
        metrics = run_cv_experiment(
            est,
            X_train,
            y_train,
            cv_split,
            model_name=name,
            preprocessor=prep_mode,
            cmap=cmap,
            ax=ax,
        )
        results.append(metrics)

    leaderboard = rank_experiments(results).round(4)
    print("\n=== 5-Fold Out-of-Fold CV Leaderboard ===")
    print(leaderboard.to_string())

    if show_plots:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    run_demo(show_plots=plt.get_backend().lower() != "agg")
