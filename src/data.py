from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import PredefinedSplit, StratifiedKFold, train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = PROJECT_ROOT / "data/raw/heart.csv"
PROCESSED_DIR = PROJECT_ROOT / "data/processed"

TARGET_COL = "HeartDisease"
CONTINUOUS_COLS = ["Age", "RestingBP", "Cholesterol", "MaxHR", "Oldpeak"]
BINARY_COLS = ["FastingBS"]
CATEGORICAL_COLS = ["Sex", "ChestPainType", "RestingECG", "ExerciseAngina", "ST_Slope"]


# Load raw heart disease data (or accept a DataFrame) and replace impossible zero values with NaN.
def clean_raw_data(data: pd.DataFrame | str | Path = RAW_DATA_PATH) -> pd.DataFrame:
    df = data if isinstance(data, pd.DataFrame) else pd.read_csv(data)
    df = df.replace({"Cholesterol": 0, "RestingBP": 0}, np.nan)
    df["Cholesterol_missing"] = df["Cholesterol"].isna().astype(int)
    return df


# Create a stratified train/test split and K-fold CV assignments on the train set, optionally saving CSVs.
def split_and_save_data(
    df: pd.DataFrame,
    *,
    target_col: str = TARGET_COL,
    test_size: float = 0.20,
    n_splits: int = 5,
    random_state: int = 42,
    output_dir: str | Path | None = PROCESSED_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        stratify=df[target_col],
        random_state=random_state,
    )
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    folds = np.empty(len(train_df), dtype=int)
    for fold, (_, val_idx) in enumerate(skf.split(train_df, train_df[target_col])):
        folds[val_idx] = fold

    cv_folds_df = pd.DataFrame({"row_idx": np.arange(len(train_df)), "fold": folds})

    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        train_df.to_csv(out_path / "train.csv", index=False)
        test_df.to_csv(out_path / "test.csv", index=False)
        cv_folds_df.to_csv(out_path / "cv_folds.csv", index=False)

    return train_df, test_df, cv_folds_df


# Load processed training features, target labels, and predefined CV fold splitter.
def load_processed_data(
    data_dir: str | Path = PROCESSED_DIR,
    *,
    target_col: str = TARGET_COL,
) -> tuple[pd.DataFrame, pd.Series, PredefinedSplit]:
    path = Path(data_dir)
    train_df = pd.read_csv(path / "train.csv")
    cv_folds = pd.read_csv(path / "cv_folds.csv").sort_values("row_idx")

    if not np.array_equal(cv_folds["row_idx"].to_numpy(), np.arange(len(train_df))):
        raise ValueError("cv_folds.csv row_idx does not align with train.csv.")

    X_train = train_df.drop(columns=[target_col])
    y_train = train_df[target_col]
    cv_split = PredefinedSplit(test_fold=cv_folds["fold"].to_numpy())
    return X_train, y_train, cv_split


# Load the holdout test features and target labels for final model evaluation.
def load_test_data(
    data_dir: str | Path = PROCESSED_DIR,
    *,
    target_col: str = TARGET_COL,
) -> tuple[pd.DataFrame, pd.Series]:
    test_df = pd.read_csv(Path(data_dir) / "test.csv")
    return test_df.drop(columns=[target_col]), test_df[target_col]
