import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data import CONTINUOUS_COLS, load_processed_data
from src.features import ENGINEERED_CONT_COLS, ClinicalFeatureEngineer, build_preprocessor


def _make_toy_features() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Age": [40, 55, 62, 48],
            "Sex": ["M", "F", "M", "F"],
            "ChestPainType": ["ATA", "NAP", "ASY", "TA"],
            "RestingBP": [140.0, np.nan, 130.0, 120.0],
            "Cholesterol": [289.0, np.nan, 210.0, np.nan],
            "FastingBS": [0, 1, 0, 1],
            "RestingECG": ["Normal", "ST", "LVH", "Normal"],
            "MaxHR": [172, 156, 130, 145],
            "ExerciseAngina": ["N", "Y", "Y", "N"],
            "Oldpeak": [0.0, 1.5, -0.5, 2.0],
            "ST_Slope": ["Up", "Flat", "Down", "Up"],
            "Cholesterol_missing": [0, 1, 0, 1],
        }
    )


def test_clinical_feature_engineer_transforms():
    X = _make_toy_features()
    eng = ClinicalFeatureEngineer().fit_transform(X)

    assert np.allclose(eng["HR_ratio"], X["MaxHR"] / (220.0 - X["Age"]))
    assert eng["Oldpeak"].tolist() == [0.0, 1.5, 0.0, 2.0]
    assert eng["Oldpeak_pos"].tolist() == [0, 1, 0, 1]
    assert X["Oldpeak"].iloc[2] == -0.5  # input DataFrame not mutated


def test_knn_preprocessor_imputes_nans_and_outputs_dense():
    X = _make_toy_features()
    Xt_with = build_preprocessor(use_cholesterol=True).fit_transform(X)
    Xt_without = build_preprocessor(use_cholesterol=False).fit_transform(X)

    assert isinstance(Xt_with, np.ndarray)
    assert isinstance(Xt_without, np.ndarray)
    assert not np.isnan(Xt_with).any()
    assert not np.isnan(Xt_without).any()
    assert Xt_with.shape[1] == Xt_without.shape[1] + 1

    chol_col = CONTINUOUS_COLS.index("Cholesterol")
    assert not np.isclose(Xt_with[1, chol_col], Xt_with[3, chol_col])


def test_unknown_categories_handled():
    X = _make_toy_features()
    prep = build_preprocessor().fit(X)

    unseen = X.iloc[[0]].assign(ChestPainType="UNKNOWN_TYPE")
    transformed = prep.transform(unseen)
    assert transformed.shape[0] == 1 and not np.isnan(transformed).any()


def run_demo(show_plots: bool = True):
    print("1. Running unit checks...")
    test_clinical_feature_engineer_transforms()
    test_knn_preprocessor_imputes_nans_and_outputs_dense()
    test_unknown_categories_handled()
    print("   All unit checks passed!\n")

    print("2. Inspecting domain-engineered + KNNImputer output on data/processed/train.csv...")
    X_train, _, _ = load_processed_data()
    prep = build_preprocessor()
    Xt = prep.fit_transform(X_train)

    print(
        f"   Input shape: {X_train.shape} -> Transformed shape: {Xt.shape} | Remaining NaNs: {int(np.isnan(Xt).sum())}"
    )

    all_cont = CONTINUOUS_COLS + ENGINEERED_CONT_COLS
    Xt_cont = Xt[:, : len(all_cont)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
    X_train[CONTINUOUS_COLS].boxplot(ax=axes[0])
    axes[0].set_title("Raw Continuous Features (X_train)")
    axes[0].tick_params(axis="x", rotation=20)

    pd.DataFrame(Xt_cont, columns=all_cont).boxplot(ax=axes[1])
    axes[1].set_title("Engineered + RobustScaler + KNNImputer (k=19)")
    axes[1].tick_params(axis="x", rotation=20)

    if show_plots:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    run_demo(show_plots=plt.get_backend().lower() != "agg")
