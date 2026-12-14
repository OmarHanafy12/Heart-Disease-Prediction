"""Cached Streamlit state loaders with self-healing model and benchmark fallbacks."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data import (
    PROCESSED_DIR,
    TARGET_COL,
    load_processed_data,
    load_test_data,
)
from src.predict import (
    explain_predictions_batch,
    get_imputed_clinical_values,
    load_model_bundle,
    predict_heart_disease,
)
from src.train import (
    CONFIG_PATH,
    DEFAULT_BENCHMARK_PATH,
    build_final_pipeline,
    export_cv_benchmark,
    load_config,
)


def _augment_display_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["HR_ratio"] = out["MaxHR"] / (220.0 - out["Age"])
    if "Cholesterol_missing" not in out.columns:
        out["Cholesterol_missing"] = out["Cholesterol"].isna().astype(int)
    return out


# Load YAML pipeline configuration once per server process.
@st.cache_resource(show_spinner=False)
def get_config() -> dict[str, Any]:
    return load_config(CONFIG_PATH)


# Load the serialized XGBoost pipeline bundle, fitting in-memory if missing or incompatible across Python/ABI versions.
@st.cache_resource(show_spinner="Loading clinical screening model...")
def get_model_bundle() -> dict[str, Any]:
    cfg = get_config()
    artifact_path = PROJECT_ROOT / cfg["model"]["artifact_path"]
    if artifact_path.exists():
        try:
            bundle = load_model_bundle(artifact_path)
            bundle.setdefault("source", "artifact")
            return bundle
        except Exception:
            pass

    X_train, y_train, _ = load_processed_data(PROCESSED_DIR)
    pipeline = build_final_pipeline(cfg).fit(X_train, y_train)
    return {
        "pipeline": pipeline,
        "threshold": float(cfg["model"]["threshold"]),
        "model_name": cfg["model"]["name"],
        "source": "fitted_fallback",
    }


# Load leak-free Train (734), Test (184), and Full (918) datasets with derived HR_ratio for EDA.
@st.cache_data(show_spinner=False)
def get_dataset_splits() -> dict[str, Any]:
    train_df = pd.read_csv(PROCESSED_DIR / "train.csv")
    test_df = pd.read_csv(PROCESSED_DIR / "test.csv")
    cv_folds = pd.read_csv(PROCESSED_DIR / "cv_folds.csv").sort_values("row_idx")

    train_aug = _augment_display_df(train_df)
    test_aug = _augment_display_df(test_df)
    full_aug = pd.concat([train_aug, test_aug], ignore_index=True)

    return {
        "train": train_aug,
        "test": test_aug,
        "full": full_aug,
        "cv_folds": cv_folds["fold"].to_numpy(),
    }


# Precompute sorted reference distributions and class medians on the training split (n=734).
@st.cache_data(show_spinner=False)
def get_train_reference_stats() -> dict[str, Any]:
    train_df = get_dataset_splits()["train"]
    ref_cols = ["Age", "RestingBP", "Cholesterol", "MaxHR", "Oldpeak", "HR_ratio"]
    stats: dict[str, Any] = {}
    for col in ref_cols:
        valid = train_df[col].dropna().to_numpy(dtype=float)
        neg = train_df.loc[train_df[TARGET_COL] == 0, col].dropna().to_numpy(dtype=float)
        pos = train_df.loc[train_df[TARGET_COL] == 1, col].dropna().to_numpy(dtype=float)
        stats[col] = {
            "sorted": np.sort(valid),
            "median_all": float(np.median(valid)),
            "median_neg": float(np.median(neg)),
            "median_pos": float(np.median(pos)),
            "q25": float(np.percentile(valid, 25)),
            "q75": float(np.percentile(valid, 75)),
        }
    return stats


# Compute training-cohort percentile (0–100) for a single continuous value.
def compute_cohort_percentile(col: str, value: float, ref_stats: dict[str, Any]) -> float:
    arr = ref_stats[col]["sorted"]
    if arr.size == 0 or pd.isna(value):
        return float("nan")
    rank = np.searchsorted(arr, float(value), side="right")
    return float(100.0 * rank / arr.size)


# Load the 9-model CV benchmark JSON, computing it dynamically if absent.
@st.cache_data(show_spinner="Computing 9-model 5-fold CV benchmark...")
def get_cv_benchmark() -> dict[str, Any]:
    if DEFAULT_BENCHMARK_PATH.exists():
        with open(DEFAULT_BENCHMARK_PATH, encoding="utf-8") as f:
            return json.load(f)
    return export_cv_benchmark(output_path=None)


# Cache holdout test predictions, imputed clinical values, and 184x11 TreeSHAP matrix.
@st.cache_data(show_spinner="Computing holdout evaluation & TreeSHAP attributions...")
def get_holdout_evaluation_cache() -> dict[str, Any]:
    bundle = get_model_bundle()
    X_test, y_test = load_test_data(PROCESSED_DIR)
    preds = predict_heart_disease(X_test, bundle=bundle)
    shap_df, base_value = explain_predictions_batch(X_test, bundle=bundle)
    imputed_df = get_imputed_clinical_values(X_test, bundle=bundle)
    return {
        "X_test": X_test,
        "y_test": y_test.to_numpy(dtype=int),
        "y_prob": preds["probability"].to_numpy(dtype=float),
        "shap_df": shap_df,
        "base_value": base_value,
        "imputed_df": imputed_df,
    }
