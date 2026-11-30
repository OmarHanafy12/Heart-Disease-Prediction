import sys
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data import (
    BINARY_COLS,
    CATEGORICAL_COLS,
    CONTINUOUS_COLS,
    TARGET_COL,
    clean_raw_data,
    load_processed_data,
    split_and_save_data,
)


def _make_sample_df(n_rows: int = 50) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    return pd.DataFrame(
        {
            "Age": rng.integers(30, 75, size=n_rows),
            "Sex": rng.choice(["M", "F"], size=n_rows),
            "ChestPainType": rng.choice(["ASY", "NAP", "ATA", "TA"], size=n_rows),
            "RestingBP": np.where(np.arange(n_rows) == 0, 0, rng.integers(100, 170, size=n_rows)),
            "Cholesterol": np.where(np.arange(n_rows) < 5, 0, rng.integers(160, 320, size=n_rows)),
            "FastingBS": rng.choice([0, 1], size=n_rows),
            "RestingECG": rng.choice(["Normal", "ST", "LVH"], size=n_rows),
            "MaxHR": rng.integers(90, 190, size=n_rows),
            "ExerciseAngina": rng.choice(["Y", "N"], size=n_rows),
            "Oldpeak": np.round(rng.uniform(-1.0, 3.5, size=n_rows), 1),
            "ST_Slope": rng.choice(["Up", "Flat", "Down"], size=n_rows),
            TARGET_COL: np.tile([0, 1], n_rows // 2),
        }
    )


def test_clean_raw_data_zeros_and_immutability():
    raw = pd.DataFrame(
        {
            "Cholesterol": [0, 220, np.nan],
            "RestingBP": [0, 130, 120],
            "Age": [45, 54, 60],
        }
    )
    cleaned = clean_raw_data(raw)

    assert (raw["Cholesterol"].iloc[0] == 0) and "Cholesterol_missing" not in raw.columns
    assert cleaned["Cholesterol"].isna().tolist() == [True, False, True]
    assert cleaned["RestingBP"].isna().tolist() == [True, False, False]
    assert cleaned["Cholesterol_missing"].tolist() == [1, 0, 1]
    assert clean_raw_data(cleaned).equals(cleaned)


def test_split_and_load_roundtrip(tmp_path: Path | None = None):
    df = clean_raw_data(_make_sample_df(50))

    tr_mem, te_mem, folds_mem = split_and_save_data(df, output_dir=None)
    assert len(tr_mem) == 40 and len(te_mem) == 10
    assert np.isclose(tr_mem[TARGET_COL].mean(), 0.5)
    assert set(folds_mem["fold"]) == {0, 1, 2, 3, 4}

    with tempfile.TemporaryDirectory() as fallback_dir:
        out_dir = tmp_path if tmp_path is not None else Path(fallback_dir)
        tr_saved, _, _ = split_and_save_data(df, output_dir=out_dir)
        X_tr, y_tr, cv_split = load_processed_data(out_dir)

        assert (out_dir / "train.csv").exists()
        assert (out_dir / "test.csv").exists()
        assert (out_dir / "cv_folds.csv").exists()
        assert len(X_tr) == len(tr_saved) == len(y_tr)
        assert TARGET_COL not in X_tr.columns
        assert cv_split.get_n_splits() == 5


def test_load_processed_data_alignment_error(tmp_path: Path | None = None):
    with tempfile.TemporaryDirectory() as fallback_dir:
        out_dir = tmp_path if tmp_path is not None else Path(fallback_dir)
        _make_sample_df(10).to_csv(out_dir / "train.csv", index=False)
        pd.DataFrame({"row_idx": np.arange(8), "fold": np.zeros(8, dtype=int)}).to_csv(
            out_dir / "cv_folds.csv", index=False
        )

        try:
            load_processed_data(out_dir)
        except ValueError as exc:
            assert "align" in str(exc)
        else:
            raise AssertionError("Expected ValueError for misaligned cv_folds.csv.")


def run_demo(show_plots: bool = True):
    print("1. Running unit checks...")
    test_clean_raw_data_zeros_and_immutability()
    test_split_and_load_roundtrip()
    test_load_processed_data_alignment_error()
    print("   All unit checks passed!\n")

    print("2. Inspecting processed training data & 5-fold CV split (test.csv untouched)...")
    X_train, y_train, cv_split = load_processed_data()
    expected_cols = set(CONTINUOUS_COLS + BINARY_COLS + CATEGORICAL_COLS + ["Cholesterol_missing"])
    assert set(X_train.columns) == expected_cols

    folds = cv_split.test_fold
    fold_rows = []
    for fold in np.unique(folds):
        val_mask = folds == fold
        fold_rows.append(
            {
                "fold": int(fold),
                "train_rows": int((~val_mask).sum()),
                "val_rows": int(val_mask.sum()),
                "val_pos_rate": round(float(y_train.loc[val_mask].mean()), 4),
                "val_chol_missing": int(X_train.loc[val_mask, "Cholesterol"].isna().sum()),
            }
        )

    summary_df = pd.DataFrame(fold_rows).set_index("fold")
    print(f"   X_train shape: {X_train.shape} | Overall positive rate: {y_train.mean():.4f}")
    print("\n=== Stratified 5-Fold Summary (train.csv) ===")
    print(summary_df.to_string())

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")

    class_by_fold = pd.crosstab(folds, y_train)
    class_by_fold.plot(kind="bar", ax=axes[0], rot=0)
    axes[0].set_title("Validation Class Counts per CV Fold")
    axes[0].set_xlabel("Fold")
    axes[0].set_ylabel("Row Count")
    axes[0].legend(["No Disease (0)", "Heart Disease (1)"])

    missing_counts = X_train.isna().sum()
    missing_counts = missing_counts[missing_counts > 0]
    axes[1].bar(missing_counts.index, missing_counts.values)
    axes[1].set_title("Missing Values in X_train")
    axes[1].set_ylabel("Missing Row Count")
    for i, val in enumerate(missing_counts.values):
        axes[1].text(i, val + 2, str(int(val)), ha="center")

    if show_plots:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    run_demo(show_plots=plt.get_backend().lower() != "agg")
