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

from src.data import load_processed_data, split_and_save_data
from src.features import build_preprocessor
from src.train import (
    EMeansClassifier,
    KMeansClassifier,
    export_cv_benchmark,
    rank_experiments,
    run_cv_experiment,
)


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

    m_default = run_cv_experiment(
        LogisticRegression(max_iter=500, random_state=42),
        X,
        y,
        cv,
        model_name="ToyLR",
        plot=False,
    )
    m_custom = run_cv_experiment(
        RandomForestClassifier(n_estimators=20, random_state=42),
        X,
        y,
        cv,
        model_name="ToyRF",
        preprocessor=build_preprocessor(n_neighbors=5, use_cholesterol=False),
        plot=False,
    )

    for m in (m_default, m_custom):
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


def test_kmeans_and_emeans_classifiers():
    from sklearn.base import clone, is_classifier

    rng = np.random.default_rng(7)
    X_neg = rng.normal(loc=-3.0, scale=0.4, size=(30, 4))
    X_pos = rng.normal(loc=3.0, scale=0.4, size=(30, 4))
    X_sep = np.vstack([X_neg, X_pos])
    y_sep = np.array([0] * 30 + [1] * 30)

    for clf in (KMeansClassifier(random_state=42), EMeansClassifier(nepochs=5, random_state=42)):
        assert is_classifier(clf)
        fitted = clone(clf).fit(X_sep, y_sep)
        probs = fitted.predict_proba(X_sep)
        preds = fitted.predict(X_sep)

        assert probs.shape == (60, 2)
        assert np.allclose(probs.sum(axis=1), 1.0)
        assert np.all((probs >= 0.0) & (probs <= 1.0))
        assert np.array_equal(preds, (probs[:, 1] >= 0.5).astype(int))
        assert np.array_equal(preds, y_sep)

    X, y = _make_toy_xy(40)
    cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
    m_km = run_cv_experiment(
        KMeansClassifier(random_state=42), X, y, cv, model_name="ToyKMeans", plot=False
    )
    m_em = run_cv_experiment(
        EMeansClassifier(nepochs=5, random_state=42), X, y, cv, model_name="ToyEMeans", plot=False
    )
    ranked = rank_experiments([m_km, m_em])
    assert set(ranked.index) == {"ToyKMeans", "ToyEMeans"}


def test_export_cv_benchmark_roundtrip(tmp_path: Path):
    import json

    X, y = _make_toy_xy(80)
    full_df = X.copy()
    full_df["HeartDisease"] = y
    data_dir = tmp_path / "processed"
    train_df, _, _ = split_and_save_data(full_df, n_splits=4, output_dir=data_dir)
    out_json = tmp_path / "cv_benchmark.json"

    payload = export_cv_benchmark(data_dir=data_dir, output_path=out_json)
    assert out_json.exists()
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded["n_train"] == len(train_df)
    assert len(loaded["leaderboard"]) == 9
    assert len(loaded["imputer_ablation"]) == 3
    assert len(loaded["xgb_oof_prob"]) == len(train_df)
    assert all(0.0 <= p <= 1.0 for p in loaded["xgb_oof_prob"])


def run_demo(show_plots: bool = True):
    print("1. Running unit checks...")
    test_run_cv_experiment_modes_and_custom_preprocessor()
    test_rank_experiments_list_and_dict_inputs()
    test_kmeans_and_emeans_classifiers()
    print("   All unit checks passed!\n")

    print("2. Running sample 5-fold CV experiments on data/processed/train.csv...")
    X_train, y_train, cv_split = load_processed_data()

    specs = [
        ("Logistic Regression", LogisticRegression(max_iter=1000, random_state=42), "Blues"),
        ("Random Forest", RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42), "Greens"),
        (
            "XGBoost",
            XGBClassifier(n_estimators=100, learning_rate=0.05, max_depth=3, eval_metric="logloss", random_state=42, n_jobs=1),
            "Oranges",
        ),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), layout="constrained")
    results = []
    for ax, (name, est, cmap) in zip(axes, specs):
        metrics = run_cv_experiment(
            est,
            X_train,
            y_train,
            cv_split,
            model_name=name,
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
