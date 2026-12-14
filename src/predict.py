from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

from src.data import (
    BINARY_COLS,
    CATEGORICAL_COLS,
    CONTINUOUS_COLS,
    PROJECT_ROOT,
    clean_raw_data,
)

DEFAULT_ARTIFACT_PATH = PROJECT_ROOT / "models/xgboost_pipeline.joblib"


# Load a serialized model bundle (fitted pipeline + tuned decision threshold).
def load_model_bundle(artifact_path: str | Path = DEFAULT_ARTIFACT_PATH) -> dict:
    return joblib.load(artifact_path)


def _prepare_input_df(data: dict | pd.DataFrame) -> pd.DataFrame:
    df = pd.DataFrame([data]) if isinstance(data, dict) else data.copy()
    return clean_raw_data(df)


# Predict heart-disease risk probabilities and binary decisions using the tuned threshold.
def predict_heart_disease(
    data: dict | pd.DataFrame,
    *,
    bundle: dict | None = None,
    artifact_path: str | Path = DEFAULT_ARTIFACT_PATH,
    threshold: float | None = None,
) -> pd.DataFrame:
    model_bundle = load_model_bundle(artifact_path) if bundle is None else bundle
    df = _prepare_input_df(data)
    thr = float(model_bundle["threshold"] if threshold is None else threshold)

    prob = model_bundle["pipeline"].predict_proba(df)[:, 1]
    pred = (prob >= thr).astype(int)
    return pd.DataFrame(
        {"probability": prob, "prediction": pred, "threshold": thr},
        index=df.index,
    )


# Compute per-feature TreeSHAP log-odds contributions aggregated back to the 11 clinical input columns.
def explain_prediction(
    data: dict | pd.DataFrame,
    *,
    bundle: dict | None = None,
    artifact_path: str | Path = DEFAULT_ARTIFACT_PATH,
    row_idx: int = 0,
) -> pd.DataFrame:
    model_bundle = load_model_bundle(artifact_path) if bundle is None else bundle
    df = _prepare_input_df(data)
    pipeline = model_bundle["pipeline"]

    prep = pipeline[0]
    estimator = pipeline[-1]
    Xt = prep.transform(df)
    shap_row = np.asarray(shap.TreeExplainer(estimator).shap_values(Xt), dtype=float)[row_idx]

    ct = prep.named_steps["columntransformer"]
    cont_cols = list(ct.transformers_[0][2])
    bin_cols = list(ct.transformers_[1][2])
    ohe = ct.named_transformers_["categorical"]

    contrib_map: dict[str, float] = {}
    offset = 0
    for col in cont_cols + bin_cols:
        contrib_map[col] = float(shap_row[offset])
        offset += 1

    for col, cats in zip(CATEGORICAL_COLS, ohe.categories_):
        n_cats = len(cats)
        contrib_map[col] = float(shap_row[offset : offset + n_cats].sum())
        offset += n_cats

    # Roll engineered terms back onto their exact source clinical inputs while preserving total SHAP sum
    if "Oldpeak_pos" in contrib_map:
        contrib_map["Oldpeak"] = contrib_map.get("Oldpeak", 0.0) + contrib_map.pop("Oldpeak_pos")
    if "HR_ratio" in contrib_map:
        hr_share = 0.5 * contrib_map.pop("HR_ratio")
        contrib_map["MaxHR"] = contrib_map.get("MaxHR", 0.0) + hr_share
        contrib_map["Age"] = contrib_map.get("Age", 0.0) + hr_share

    base_cols = [c for c in CONTINUOUS_COLS + BINARY_COLS + CATEGORICAL_COLS if c in contrib_map]
    rows = [
        {
            "feature": col,
            "value": df.iloc[row_idx][col],
            "shap_value": contrib_map[col],
        }
        for col in base_cols
    ]
    out = pd.DataFrame(rows)
    return out.iloc[np.argsort(-out["shap_value"].abs().to_numpy())].reset_index(drop=True)
