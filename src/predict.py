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


# Compute vectorized per-feature TreeSHAP log-odds contributions aggregated back to the 11 clinical input columns.
def explain_predictions_batch(
    data: dict | pd.DataFrame,
    *,
    bundle: dict | None = None,
    artifact_path: str | Path = DEFAULT_ARTIFACT_PATH,
) -> tuple[pd.DataFrame, float]:
    model_bundle = load_model_bundle(artifact_path) if bundle is None else bundle
    df = _prepare_input_df(data)
    pipeline = model_bundle["pipeline"]

    prep = pipeline[0]
    estimator = pipeline[-1]
    Xt = prep.transform(df)
    explainer = shap.TreeExplainer(estimator)
    shap_matrix = np.asarray(explainer.shap_values(Xt), dtype=float)
    if shap_matrix.ndim == 1:
        shap_matrix = shap_matrix.reshape(1, -1)

    ct = prep.named_steps["columntransformer"]
    cont_cols = list(ct.transformers_[0][2])
    bin_cols = list(ct.transformers_[1][2])
    ohe = ct.named_transformers_["categorical"]

    contrib_cols: dict[str, np.ndarray] = {}
    offset = 0
    for col in cont_cols + bin_cols:
        contrib_cols[col] = shap_matrix[:, offset]
        offset += 1

    for col, cats in zip(CATEGORICAL_COLS, ohe.categories_):
        n_cats = len(cats)
        contrib_cols[col] = shap_matrix[:, offset : offset + n_cats].sum(axis=1)
        offset += n_cats

    # Roll engineered terms back onto their exact source clinical inputs while preserving total SHAP sum
    if "Oldpeak_pos" in contrib_cols:
        contrib_cols["Oldpeak"] = contrib_cols.get("Oldpeak", 0.0) + contrib_cols.pop("Oldpeak_pos")
    if "HR_ratio" in contrib_cols:
        hr_share = 0.5 * contrib_cols.pop("HR_ratio")
        contrib_cols["MaxHR"] = contrib_cols.get("MaxHR", 0.0) + hr_share
        contrib_cols["Age"] = contrib_cols.get("Age", 0.0) + hr_share

    base_cols = [c for c in CONTINUOUS_COLS + BINARY_COLS + CATEGORICAL_COLS if c in contrib_cols]
    shap_df = pd.DataFrame({col: contrib_cols[col] for col in base_cols}, index=df.index)
    expected = np.asarray(explainer.expected_value, dtype=float).ravel()
    base_value = float(expected[0]) if expected.size else 0.0
    return shap_df, base_value


# Compute per-feature TreeSHAP log-odds contributions aggregated back to the 11 clinical input columns.
def explain_prediction(
    data: dict | pd.DataFrame,
    *,
    bundle: dict | None = None,
    artifact_path: str | Path = DEFAULT_ARTIFACT_PATH,
    row_idx: int = 0,
) -> pd.DataFrame:
    df = _prepare_input_df(data)
    shap_df, _ = explain_predictions_batch(df, bundle=bundle, artifact_path=artifact_path)
    row_shap = shap_df.iloc[row_idx]
    rows = [
        {
            "feature": col,
            "value": df.iloc[row_idx][col],
            "shap_value": float(row_shap[col]),
        }
        for col in shap_df.columns
    ]
    out = pd.DataFrame(rows)
    return out.iloc[np.argsort(-out["shap_value"].abs().to_numpy())].reset_index(drop=True)


# Recover KNN-imputed continuous clinical values (and HR_ratio) in original units from the fitted preprocessor.
def get_imputed_clinical_values(
    data: dict | pd.DataFrame,
    *,
    bundle: dict | None = None,
    artifact_path: str | Path = DEFAULT_ARTIFACT_PATH,
) -> pd.DataFrame:
    model_bundle = load_model_bundle(artifact_path) if bundle is None else bundle
    df = _prepare_input_df(data)
    prep = model_bundle["pipeline"][0]
    Xt = prep.transform(df)

    ct = prep.named_steps["columntransformer"]
    cont_cols = list(ct.transformers_[0][2])
    scaler = ct.named_transformers_["continuous"]
    inv_cont = scaler.inverse_transform(Xt[:, : len(cont_cols)])
    return pd.DataFrame(inv_cont, columns=cont_cols, index=df.index)
