import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

from src.data import BINARY_COLS, CATEGORICAL_COLS, CONTINUOUS_COLS

ENGINEERED_CONT_COLS = ["HR_ratio"]
ENGINEERED_BIN_COLS = ["Oldpeak_pos"]


# Stateless clinical domain feature transformer: chronotropic HR ratio and non-negative Oldpeak decomposition.
class ClinicalFeatureEngineer(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        df["HR_ratio"] = df["MaxHR"] / (220.0 - df["Age"])
        df["Oldpeak_pos"] = (df["Oldpeak"] > 0).astype(int)
        df["Oldpeak"] = df["Oldpeak"].clip(lower=0.0)
        return df


# Build a unified preprocessing pipeline: domain features -> RobustScaler + OneHotEncoder -> distance-weighted KNNImputer.
def build_preprocessor(
    *,
    n_neighbors: int = 19,
    weights: str = "distance",
    use_cholesterol: bool = True,
) -> Pipeline:
    base_cont = (
        CONTINUOUS_COLS
        if use_cholesterol
        else [c for c in CONTINUOUS_COLS if c != "Cholesterol"]
    )
    cont_cols = base_cont + ENGINEERED_CONT_COLS
    bin_cols = BINARY_COLS + ENGINEERED_BIN_COLS

    encoder = ColumnTransformer(
        [
            ("continuous", RobustScaler(), cont_cols),
            ("binary", SimpleImputer(strategy="most_frequent"), bin_cols),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_COLS,
            ),
        ]
    )
    return make_pipeline(
        ClinicalFeatureEngineer(),
        encoder,
        KNNImputer(n_neighbors=n_neighbors, weights=weights),
    )
