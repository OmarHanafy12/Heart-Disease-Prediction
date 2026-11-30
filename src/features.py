from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

from src.data import BINARY_COLS, CATEGORICAL_COLS, CONTINUOUS_COLS


# Build a ColumnTransformer for scaled (linear/SVM/KNN), Random Forest, or XGBoost models.
def build_preprocessor(
    mode: str = "scaled",
    *,
    use_cholesterol: bool = True,
) -> ColumnTransformer:
    cont_cols = (
        CONTINUOUS_COLS
        if use_cholesterol
        else [c for c in CONTINUOUS_COLS if c != "Cholesterol"]
    )
    ohe = OneHotEncoder(handle_unknown="ignore")

    if mode == "xgb":
        return ColumnTransformer(
            [
                ("numeric", "passthrough", cont_cols + BINARY_COLS),
                ("categorical", ohe, CATEGORICAL_COLS),
            ],
            sparse_threshold=0.0,
        )

    if mode == "scaled":
        cont_step = make_pipeline(SimpleImputer(strategy="median"), RobustScaler())
    elif mode == "rf":
        cont_step = SimpleImputer(strategy="median")
    else:
        raise ValueError(
            f"Unknown preprocessor mode: {mode!r}. Expected 'scaled', 'rf', or 'xgb'."
        )

    return ColumnTransformer(
        [
            ("continuous", cont_step, cont_cols),
            ("binary", SimpleImputer(strategy="most_frequent"), BINARY_COLS),
            ("categorical", ohe, CATEGORICAL_COLS),
        ]
    )
