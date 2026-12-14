"""Clinical feature metadata, presets, risk banding, threshold UI helpers, and CSV validation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from src.data import BINARY_COLS, CATEGORICAL_COLS, CONTINUOUS_COLS, TARGET_COL

REQUIRED_FEATURE_COLS: list[str] = CONTINUOUS_COLS + BINARY_COLS + CATEGORICAL_COLS

# Theme-safe semantic palette
COLOR_LOW = "#0D9488"
COLOR_BORDERLINE = "#D97706"
COLOR_HIGH = "#DC2626"
COLOR_SLATE = "#475569"
COLOR_PRIMARY = "#0F766E"
COLOR_NEGATIVE_CLASS = "#0D9488"
COLOR_POSITIVE_CLASS = "#DC2626"

THRESHOLD_PRESETS: dict[str, float | None] = {
    "0.34 — Clinical Screening (Default)": 0.34,
    "0.44 — Balanced Max-F1": 0.44,
    "0.50 — Standard Cutoff": 0.50,
    "Custom": None,
}

FEATURE_SPECS: dict[str, dict[str, Any]] = {
    "Age": {
        "label": "Age",
        "unit": "years",
        "kind": "continuous",
        "min": 18,
        "max": 100,
        "widget_min": 25,
        "widget_max": 85,
        "train_min": 29.0,
        "train_max": 77.0,
        "step": 1,
        "default": 54,
        "help": "Patient age in years (training cohort range: 29–77).",
    },
    "Sex": {
        "label": "Biological Sex",
        "unit": "",
        "kind": "categorical",
        "options": ["M", "F"],
        "display_map": {"M": "Male (M)", "F": "Female (F)"},
        "default": "M",
        "help": "Biological sex recorded in the clinical dataset.",
    },
    "RestingBP": {
        "label": "Resting Blood Pressure",
        "unit": "mm Hg",
        "kind": "continuous",
        "min": 60,
        "max": 250,
        "widget_min": 80,
        "widget_max": 210,
        "train_min": 92.0,
        "train_max": 200.0,
        "step": 1,
        "default": 130,
        "help": "Resting systolic blood pressure in mm Hg (0 is treated as unmeasured and KNN-imputed).",
    },
    "Cholesterol": {
        "label": "Serum Cholesterol",
        "unit": "mg/dL",
        "kind": "continuous",
        "min": 50,
        "max": 650,
        "widget_min": 85,
        "widget_max": 605,
        "train_min": 85.0,
        "train_max": 603.0,
        "step": 1,
        "default": 238,
        "help": "Serum cholesterol in mg/dL (0 or unmeasured values are KNN-imputed from 19 clinical neighbors).",
    },
    "FastingBS": {
        "label": "Fasting Blood Sugar > 120 mg/dL",
        "unit": "",
        "kind": "binary",
        "options": [0, 1],
        "display_map": {0: "No — ≤ 120 mg/dL (0)", 1: "Yes — > 120 mg/dL (1)"},
        "default": 0,
        "help": "Indicator for elevated fasting blood sugar (> 120 mg/dL).",
    },
    "RestingECG": {
        "label": "Resting ECG",
        "unit": "",
        "kind": "categorical",
        "options": ["Normal", "ST", "LVH"],
        "display_map": {
            "Normal": "Normal",
            "ST": "ST-T Wave Abnormality (ST)",
            "LVH": "Left Ventricular Hypertrophy (LVH)",
        },
        "default": "Normal",
        "help": "Resting electrocardiogram interpretation.",
    },
    "ChestPainType": {
        "label": "Chest Pain Type",
        "unit": "",
        "kind": "categorical",
        "options": ["ASY", "NAP", "ATA", "TA"],
        "display_map": {
            "ASY": "Asymptomatic (ASY)",
            "NAP": "Non-Anginal Pain (NAP)",
            "ATA": "Atypical Angina (ATA)",
            "TA": "Typical Angina (TA)",
        },
        "default": "NAP",
        "help": "Presenting chest pain classification; asymptomatic (ASY) carries strong risk signal.",
    },
    "MaxHR": {
        "label": "Maximum Heart Rate Achieved",
        "unit": "bpm",
        "kind": "continuous",
        "min": 50,
        "max": 220,
        "widget_min": 60,
        "widget_max": 205,
        "train_min": 60.0,
        "train_max": 202.0,
        "step": 1,
        "default": 140,
        "help": "Peak heart rate achieved during exercise stress testing (bpm).",
    },
    "ExerciseAngina": {
        "label": "Exercise-Induced Angina",
        "unit": "",
        "kind": "categorical",
        "options": ["N", "Y"],
        "display_map": {"N": "No (N)", "Y": "Yes (Y)"},
        "default": "N",
        "help": "Whether angina symptoms were provoked during exercise testing.",
    },
    "Oldpeak": {
        "label": "ST Depression (Oldpeak)",
        "unit": "mm",
        "kind": "continuous",
        "min": -3.0,
        "max": 7.0,
        "widget_min": -2.6,
        "widget_max": 6.2,
        "train_min": -2.6,
        "train_max": 5.6,
        "step": 0.1,
        "default": 0.5,
        "help": "Exercise-induced ST segment depression relative to rest (values < 0 are clipped at 0 with an Oldpeak > 0 flag).",
    },
    "ST_Slope": {
        "label": "Peak Exercise ST Slope",
        "unit": "",
        "kind": "categorical",
        "options": ["Up", "Flat", "Down"],
        "display_map": {
            "Up": "Upsloping (Up)",
            "Flat": "Flat",
            "Down": "Downsloping (Down)",
        },
        "default": "Up",
        "help": "Slope of the peak exercise ST segment — strongest single predictor in the model.",
    },
    "HR_ratio": {
        "label": "Chronotropic Index (HR_ratio)",
        "unit": "ratio",
        "kind": "engineered",
        "train_min": 0.35,
        "train_max": 1.25,
        "help": "Engineered ratio MaxHR / (220 - Age) measuring chronotropic competence during exercise.",
    },
}

PATIENT_PRESETS: dict[str, dict[str, Any]] = {
    "Low-Risk Profile": {
        "description": "44yo female with atypical angina, upsloping ST segment, and strong exercise heart rate.",
        "values": {
            "Age": 44,
            "Sex": "F",
            "ChestPainType": "ATA",
            "RestingBP": 120,
            "Cholesterol": 215,
            "FastingBS": 0,
            "RestingECG": "Normal",
            "MaxHR": 168,
            "ExerciseAngina": "N",
            "Oldpeak": 0.0,
            "ST_Slope": "Up",
        },
    },
    "Borderline Screening Case": {
        "description": "49yo male with non-anginal pain, flat ST slope, and moderate Oldpeak — illustrates the 0.34 screening window.",
        "values": {
            "Age": 49,
            "Sex": "M",
            "ChestPainType": "NAP",
            "RestingBP": 120,
            "Cholesterol": 188,
            "FastingBS": 0,
            "RestingECG": "Normal",
            "MaxHR": 139,
            "ExerciseAngina": "N",
            "Oldpeak": 2.0,
            "ST_Slope": "Flat",
        },
    },
    "High-Risk Silent Ischemia": {
        "description": "61yo male with asymptomatic presentation, elevated fasting glucose, exercise angina, and flat ST slope.",
        "values": {
            "Age": 61,
            "Sex": "M",
            "ChestPainType": "ASY",
            "RestingBP": 148,
            "Cholesterol": 285,
            "FastingBS": 1,
            "RestingECG": "ST",
            "MaxHR": 114,
            "ExerciseAngina": "Y",
            "Oldpeak": 2.4,
            "ST_Slope": "Flat",
        },
    },
    "Unmeasured Cholesterol Case": {
        "description": "58yo male with unrecorded Cholesterol — demonstrates distance-weighted KNNImputer(k=19) reconstruction.",
        "values": {
            "Age": 58,
            "Sex": "M",
            "ChestPainType": "ASY",
            "RestingBP": 140,
            "Cholesterol": None,
            "FastingBS": 1,
            "RestingECG": "ST",
            "MaxHR": 118,
            "ExerciseAngina": "Y",
            "Oldpeak": 2.2,
            "ST_Slope": "Flat",
        },
    },
}


@dataclass(frozen=True)
class RiskTier:
    """Clinical risk tier classification relative to the active screening threshold."""

    label: str
    short_label: str
    screen_positive: bool
    color: str
    guidance: str


# Classify a predicted probability into Low, Borderline Screen-Positive, or High risk tiers.
def classify_risk_tier(probability: float, threshold: float = 0.34) -> RiskTier:
    high_cutoff = max(0.65, float(threshold))
    if probability < threshold:
        return RiskTier(
            label="Low Risk (Screen Negative)",
            short_label="Low",
            screen_positive=False,
            color=COLOR_LOW,
            guidance=f"Below active screening cutoff ({threshold:.2f}). Routine follow-up per clinical judgment.",
        )
    if probability < high_cutoff:
        return RiskTier(
            label="Borderline Risk (Screen Positive)",
            short_label="Borderline",
            screen_positive=True,
            color=COLOR_BORDERLINE,
            guidance=f"At or above screening cutoff ({threshold:.2f}) but below {high_cutoff:.2f}; prioritize confirmatory review.",
        )
    return RiskTier(
        label="High Risk (Screen Positive)",
        short_label="High",
        screen_positive=True,
        color=COLOR_HIGH,
        guidance=f"Substantially elevated risk (≥ {high_cutoff:.2f}); strong priority for diagnostic workup.",
    )


# Format a raw clinical feature value cleanly for tooltips, tables, and SHAP labels.
def format_feature_value(feature: str, value: Any) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)) or pd.isna(value):
        return "Missing (KNN-imputed)"
    spec = FEATURE_SPECS.get(feature, {})
    display_map = spec.get("display_map")
    if display_map is not None:
        key = int(value) if feature == "FastingBS" else value
        if key in display_map:
            return str(display_map[key])
    unit = spec.get("unit", "")
    if feature == "Oldpeak":
        num_str = f"{float(value):.1f}"
    elif feature == "HR_ratio":
        num_str = f"{float(value):.2f}"
    elif isinstance(value, (int, float, np.integer, np.floating)):
        num_str = f"{float(value):.0f}"
    else:
        num_str = str(value)
    return f"{num_str} {unit}".strip()


# Render a shared threshold preset + custom slider widget returning the active float cutoff.
def render_threshold_control(key_prefix: str, *, default_threshold: float = 0.34) -> float:
    preset_labels = list(THRESHOLD_PRESETS.keys())
    choice = st.radio(
        "Decision Threshold",
        options=preset_labels,
        index=0,
        horizontal=True,
        key=f"{key_prefix}_thr_preset",
        help="0.34 is the locked clinical screening cutoff achieving ≥92% CV recall.",
    )
    preset_val = THRESHOLD_PRESETS[choice]
    if preset_val is not None:
        return float(preset_val)
    return float(
        st.slider(
            "Custom Probability Cutoff",
            min_value=0.05,
            max_value=0.95,
            value=float(default_threshold),
            step=0.01,
            key=f"{key_prefix}_thr_custom",
        )
    )


# Validate an uploaded batch DataFrame against the 11 clinical features and optional target column.
def validate_batch_dataframe(df: pd.DataFrame) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []

    if df.empty:
        return {
            "valid": False,
            "errors": ["Uploaded CSV contains 0 rows."],
            "warnings": [],
            "cleaned_df": df.copy(),
            "extra_cols": [],
            "has_target": False,
            "stats": {},
        }

    missing_cols = [c for c in REQUIRED_FEATURE_COLS if c not in df.columns]
    if missing_cols:
        return {
            "valid": False,
            "errors": [f"Missing required columns: {', '.join(missing_cols)}"],
            "warnings": [],
            "cleaned_df": df.copy(),
            "extra_cols": [],
            "has_target": False,
            "stats": {},
        }

    work = df.copy()
    numeric_cols = CONTINUOUS_COLS + BINARY_COLS
    for col in numeric_cols:
        coerced = pd.to_numeric(work[col], errors="coerce")
        bad_mask = work[col].notna() & coerced.isna()
        if bad_mask.any():
            errors.append(
                f"Column `{col}` has {int(bad_mask.sum())} non-numeric value(s)."
            )
        work[col] = coerced

    for col in CATEGORICAL_COLS:
        allowed = set(FEATURE_SPECS[col]["options"])
        series = work[col].astype("string").str.strip()
        work[col] = series
        invalid_mask = series.isna() | (~series.isin(allowed))
        if invalid_mask.any():
            bad_vals = sorted(set(series[invalid_mask].dropna().tolist()))
            errors.append(
                f"Column `{col}` contains unsupported/missing values {bad_vals or ['<NA>']}; "
                f"expected {sorted(allowed)}."
            )

    if (work["Age"] >= 220).any():
        errors.append("`Age` must be strictly below 220 to compute chronotropic HR_ratio.")

    if work["FastingBS"].dropna().isin([0, 1]).all() is False:
        errors.append("`FastingBS` values must be 0 or 1.")

    has_target = False
    if TARGET_COL in work.columns:
        t_num = pd.to_numeric(work[TARGET_COL], errors="coerce")
        if t_num.isna().any() or not t_num.isin([0, 1]).all():
            warnings.append(
                f"`{TARGET_COL}` column was found but contains non-binary or missing values; "
                "ground-truth evaluation metrics will be skipped."
            )
        else:
            work[TARGET_COL] = t_num.astype(int)
            has_target = True

    chol_zero = int((work["Cholesterol"] == 0).sum())
    chol_na = int(work["Cholesterol"].isna().sum())
    bp_zero = int((work["RestingBP"] == 0).sum())
    bp_na = int(work["RestingBP"].isna().sum())
    if chol_zero + chol_na > 0:
        warnings.append(
            f"{chol_zero + chol_na} row(s) have missing/zero `Cholesterol` and will be reconstructed via KNNImputer(k=19)."
        )
    if bp_zero + bp_na > 0:
        warnings.append(
            f"{bp_zero + bp_na} row(s) have missing/zero `RestingBP` and will be reconstructed via KNNImputer(k=19)."
        )

    for col in ["Age", "RestingBP", "Cholesterol", "MaxHR", "Oldpeak"]:
        spec = FEATURE_SPECS[col]
        vals = work[col].dropna()
        if col in ("Cholesterol", "RestingBP"):
            vals = vals[vals != 0]
        oob = int(((vals < spec["min"]) | (vals > spec["max"])).sum())
        if oob > 0:
            warnings.append(
                f"{oob} row(s) have `{col}` outside expected clinical bounds [{spec['min']}, {spec['max']}]."
            )

    extra_cols = [c for c in work.columns if c not in REQUIRED_FEATURE_COLS and c != TARGET_COL]
    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "cleaned_df": work,
        "extra_cols": extra_cols,
        "has_target": has_target,
        "stats": {
            "n_rows": int(len(work)),
            "chol_imputed": chol_zero + chol_na,
            "bp_imputed": bp_zero + bp_na,
        },
    }


# Format top-N SHAP contributors for a DataFrame of rows into concise human-readable strings.
def summarize_top_shap_drivers(shap_df: pd.DataFrame, *, top_k: int = 3) -> list[str]:
    cols = np.asarray(shap_df.columns)
    vals = shap_df.to_numpy(dtype=float)
    summaries: list[str] = []
    for row in vals:
        order = np.argsort(-np.abs(row))[:top_k]
        parts = [f"{cols[idx]} ({row[idx]:+.2f})" for idx in order]
        summaries.append(", ".join(parts))
    return summaries
