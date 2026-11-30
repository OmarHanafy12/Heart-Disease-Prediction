import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data import CONTINUOUS_COLS, load_processed_data
from src.features import build_preprocessor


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


def _to_dense(matrix) -> np.ndarray:
    return matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix, dtype=float)


def test_scaled_and_rf_preprocessors_impute_nans():
    X = _make_toy_features()

    for mode in ("scaled", "rf"):
        Xt_with = _to_dense(build_preprocessor(mode, use_cholesterol=True).fit_transform(X))
        Xt_without = _to_dense(build_preprocessor(mode, use_cholesterol=False).fit_transform(X))

        assert not np.isnan(Xt_with).any()
        assert not np.isnan(Xt_without).any()
        assert Xt_with.shape[1] == Xt_without.shape[1] + 1


def test_xgb_preprocessor_preserves_nans_and_dense_output():
    X = _make_toy_features()
    Xt = build_preprocessor("xgb", use_cholesterol=True).fit_transform(X)

    assert isinstance(Xt, np.ndarray)
    assert np.isnan(Xt).sum() == 3


def test_unknown_categories_and_invalid_mode():
    X = _make_toy_features()
    prep = build_preprocessor("scaled").fit(X)

    unseen = X.iloc[[0]].assign(ChestPainType="UNKNOWN_TYPE")
    transformed = _to_dense(prep.transform(unseen))
    assert transformed.shape[0] == 1 and not np.isnan(transformed).any()

    try:
        build_preprocessor("invalid_mode")
    except ValueError as exc:
        assert "Unknown preprocessor mode" in str(exc)
    else:
        raise AssertionError("Expected ValueError for invalid preprocessor mode.")


def run_demo(show_plots: bool = True):
    print("1. Running unit checks...")
    test_scaled_and_rf_preprocessors_impute_nans()
    test_xgb_preprocessor_preserves_nans_and_dense_output()
    test_unknown_categories_and_invalid_mode()
    print("   All unit checks passed!\n")

    print("2. Inspecting preprocessor outputs on data/processed/train.csv...")
    X_train, _, _ = load_processed_data()

    rows = []
    for mode in ("scaled", "rf", "xgb"):
        for use_chol in (True, False):
            prep = build_preprocessor(mode, use_cholesterol=use_chol)
            Xt = _to_dense(prep.fit_transform(X_train))
            rows.append(
                {
                    "mode": mode,
                    "use_cholesterol": use_chol,
                    "n_samples": Xt.shape[0],
                    "n_features": Xt.shape[1],
                    "nan_count": int(np.isnan(Xt).sum()),
                }
            )

    summary_df = pd.DataFrame(rows)
    print("\n=== Preprocessor Variants Summary ===")
    print(summary_df.to_string(index=False))

    scaled_prep = build_preprocessor("scaled", use_cholesterol=True)
    Xt_scaled = _to_dense(scaled_prep.fit_transform(X_train))[:, : len(CONTINUOUS_COLS)]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
    X_train[CONTINUOUS_COLS].boxplot(ax=axes[0])
    axes[0].set_title("Raw Continuous Features (X_train)")
    axes[0].tick_params(axis="x", rotation=20)

    pd.DataFrame(Xt_scaled, columns=CONTINUOUS_COLS).boxplot(ax=axes[1])
    axes[1].set_title("After Median Impute + RobustScaler")
    axes[1].tick_params(axis="x", rotation=20)

    if show_plots:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    run_demo(show_plots=plt.get_backend().lower() != "agg")
