"""View 1: Single-Patient Clinical Risk Screener & TreeSHAP Explainer."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from app.charts import build_patient_shap_chart, build_risk_tier_bar
from app.clinical_meta import (
    FEATURE_SPECS,
    PATIENT_PRESETS,
    classify_risk_tier,
    format_feature_value,
    render_threshold_control,
)
from app.state import (
    compute_cohort_percentile,
    get_dataset_splits,
    get_model_bundle,
    get_train_reference_stats,
)
from src.data import TARGET_COL
from src.predict import (
    explain_prediction,
    get_imputed_clinical_values,
    predict_heart_disease,
)


def _apply_patient_values_to_state(values: dict[str, Any]) -> None:
    st.session_state["scr_Age"] = int(values["Age"])
    st.session_state["scr_Sex"] = str(values["Sex"])
    st.session_state["scr_ChestPainType"] = str(values["ChestPainType"])

    bp_val = values.get("RestingBP")
    bp_missing = bp_val is None or pd.isna(bp_val) or float(bp_val) == 0.0
    st.session_state["scr_bp_missing"] = bool(bp_missing)
    st.session_state["scr_RestingBP"] = (
        int(FEATURE_SPECS["RestingBP"]["default"]) if bp_missing else int(round(float(bp_val)))
    )

    chol_val = values.get("Cholesterol")
    chol_missing = chol_val is None or pd.isna(chol_val) or float(chol_val) == 0.0
    st.session_state["scr_chol_missing"] = bool(chol_missing)
    st.session_state["scr_Cholesterol"] = (
        int(FEATURE_SPECS["Cholesterol"]["default"])
        if chol_missing
        else int(round(float(chol_val)))
    )

    st.session_state["scr_FastingBS"] = int(values["FastingBS"])
    st.session_state["scr_RestingECG"] = str(values["RestingECG"])
    st.session_state["scr_MaxHR"] = int(values["MaxHR"])
    st.session_state["scr_ExerciseAngina"] = str(values["ExerciseAngina"])
    st.session_state["scr_Oldpeak"] = float(round(float(values["Oldpeak"]), 1))
    st.session_state["scr_ST_Slope"] = str(values["ST_Slope"])


def _init_screener_state() -> None:
    if "scr_Age" not in st.session_state:
        st.session_state["scr_preset"] = "Borderline Screening Case"
        st.session_state["scr_holdout_idx"] = 3
        st.session_state["scr_holdout_true"] = None
        _apply_patient_values_to_state(PATIENT_PRESETS["Borderline Screening Case"]["values"])


def _on_preset_change() -> None:
    choice = st.session_state["scr_preset"]
    if choice in PATIENT_PRESETS:
        st.session_state["scr_holdout_true"] = None
        _apply_patient_values_to_state(PATIENT_PRESETS[choice]["values"])
    elif choice == "Holdout Test Sample":
        _on_holdout_idx_change()


def _on_holdout_idx_change() -> None:
    test_df = get_dataset_splits()["test"]
    idx = int(st.session_state.get("scr_holdout_idx", 0))
    row = test_df.iloc[idx]
    st.session_state["scr_holdout_true"] = int(row[TARGET_COL])
    _apply_patient_values_to_state(row.to_dict())


def _build_patient_dict_from_state() -> dict[str, Any]:
    return {
        "Age": int(st.session_state["scr_Age"]),
        "Sex": st.session_state["scr_Sex"],
        "ChestPainType": st.session_state["scr_ChestPainType"],
        "RestingBP": (
            np.nan
            if st.session_state["scr_bp_missing"]
            else float(st.session_state["scr_RestingBP"])
        ),
        "Cholesterol": (
            np.nan
            if st.session_state["scr_chol_missing"]
            else float(st.session_state["scr_Cholesterol"])
        ),
        "FastingBS": int(st.session_state["scr_FastingBS"]),
        "RestingECG": st.session_state["scr_RestingECG"],
        "MaxHR": int(st.session_state["scr_MaxHR"]),
        "ExerciseAngina": st.session_state["scr_ExerciseAngina"],
        "Oldpeak": float(st.session_state["scr_Oldpeak"]),
        "ST_Slope": st.session_state["scr_ST_Slope"],
    }


def _render_clinical_inputs(imputed_row: pd.Series) -> None:
    with st.container(border=True):
        st.subheader("Patient Clinical Profile")
        st.caption("Adjust any measurement below for real-time what-if risk and SHAP updates.")

        st.markdown("**1. Demographics**")
        c1, c2 = st.columns([3, 2])
        with c1:
            st.slider(
                "Age (years)",
                min_value=FEATURE_SPECS["Age"]["widget_min"],
                max_value=FEATURE_SPECS["Age"]["widget_max"],
                step=1,
                key="scr_Age",
                help=FEATURE_SPECS["Age"]["help"],
            )
        with c2:
            st.radio(
                "Biological Sex",
                options=FEATURE_SPECS["Sex"]["options"],
                format_func=lambda v: FEATURE_SPECS["Sex"]["display_map"][v],
                horizontal=True,
                key="scr_Sex",
                help=FEATURE_SPECS["Sex"]["help"],
            )

        st.markdown("**2. Resting Vitals & Labs**")
        bp_col, chol_col = st.columns(2)
        with bp_col:
            bp_missing = st.checkbox(
                "RestingBP not measured (KNN-impute)",
                key="scr_bp_missing",
                help="Simulate unrecorded blood pressure; reconstructed via 19 nearest clinical neighbors.",
            )
            st.slider(
                "Resting Blood Pressure (mm Hg)",
                min_value=FEATURE_SPECS["RestingBP"]["widget_min"],
                max_value=FEATURE_SPECS["RestingBP"]["widget_max"],
                step=1,
                key="scr_RestingBP",
                disabled=bp_missing,
                help=FEATURE_SPECS["RestingBP"]["help"],
            )
            if bp_missing:
                st.caption(
                    f":blue[KNN-imputed RestingBP: **{imputed_row['RestingBP']:.0f} mm Hg**]"
                )

        with chol_col:
            chol_missing = st.checkbox(
                "Cholesterol not measured (KNN-impute)",
                key="scr_chol_missing",
                help="Prevents MNAR hospital-cohort missingness shortcuts by reconstructing Cholesterol from clinical neighbors.",
            )
            st.slider(
                "Serum Cholesterol (mg/dL)",
                min_value=FEATURE_SPECS["Cholesterol"]["widget_min"],
                max_value=FEATURE_SPECS["Cholesterol"]["widget_max"],
                step=1,
                key="scr_Cholesterol",
                disabled=chol_missing,
                help=FEATURE_SPECS["Cholesterol"]["help"],
            )
            if chol_missing:
                st.caption(
                    f":blue[KNN-imputed Cholesterol: **{imputed_row['Cholesterol']:.0f} mg/dL**]"
                )

        fbs_col, ecg_col = st.columns(2)
        with fbs_col:
            st.radio(
                "Fasting Blood Sugar",
                options=FEATURE_SPECS["FastingBS"]["options"],
                format_func=lambda v: FEATURE_SPECS["FastingBS"]["display_map"][v],
                horizontal=True,
                key="scr_FastingBS",
                help=FEATURE_SPECS["FastingBS"]["help"],
            )
        with ecg_col:
            st.selectbox(
                "Resting ECG",
                options=FEATURE_SPECS["RestingECG"]["options"],
                format_func=lambda v: FEATURE_SPECS["RestingECG"]["display_map"][v],
                key="scr_RestingECG",
                help=FEATURE_SPECS["RestingECG"]["help"],
            )

        st.markdown("**3. Exercise Stress ECG & Symptoms**")
        st.selectbox(
            "Chest Pain Type",
            options=FEATURE_SPECS["ChestPainType"]["options"],
            format_func=lambda v: FEATURE_SPECS["ChestPainType"]["display_map"][v],
            key="scr_ChestPainType",
            help=FEATURE_SPECS["ChestPainType"]["help"],
        )

        hr_col, ang_col = st.columns([3, 2])
        with hr_col:
            st.slider(
                "Maximum Heart Rate (bpm)",
                min_value=FEATURE_SPECS["MaxHR"]["widget_min"],
                max_value=FEATURE_SPECS["MaxHR"]["widget_max"],
                step=1,
                key="scr_MaxHR",
                help=FEATURE_SPECS["MaxHR"]["help"],
            )
            hr_ratio = float(st.session_state["scr_MaxHR"]) / (220.0 - float(st.session_state["scr_Age"]))
            st.caption(f"Chronotropic Index (`MaxHR / (220 - Age)`): **{hr_ratio:.2f}** ({hr_ratio:.0%})")
        with ang_col:
            st.radio(
                "Exercise-Induced Angina",
                options=FEATURE_SPECS["ExerciseAngina"]["options"],
                format_func=lambda v: FEATURE_SPECS["ExerciseAngina"]["display_map"][v],
                horizontal=True,
                key="scr_ExerciseAngina",
                help=FEATURE_SPECS["ExerciseAngina"]["help"],
            )

        op_col, st_col = st.columns([3, 2])
        with op_col:
            st.slider(
                "ST Depression — Oldpeak (mm)",
                min_value=float(FEATURE_SPECS["Oldpeak"]["widget_min"]),
                max_value=float(FEATURE_SPECS["Oldpeak"]["widget_max"]),
                step=0.1,
                key="scr_Oldpeak",
                help=FEATURE_SPECS["Oldpeak"]["help"],
            )
        with st_col:
            st.radio(
                "Peak Exercise ST Slope",
                options=FEATURE_SPECS["ST_Slope"]["options"],
                format_func=lambda v: FEATURE_SPECS["ST_Slope"]["display_map"][v],
                horizontal=True,
                key="scr_ST_Slope",
                help=FEATURE_SPECS["ST_Slope"]["help"],
            )


def _render_cohort_context_table(
    patient: dict[str, Any],
    imputed_row: pd.Series,
    ref_stats: dict[str, Any],
) -> None:
    rows: list[dict[str, str]] = []
    for col in ["Age", "RestingBP", "Cholesterol", "MaxHR", "Oldpeak", "HR_ratio"]:
        raw_val = patient.get(col) if col != "HR_ratio" else imputed_row[col]
        is_imputed = col in ("RestingBP", "Cholesterol") and pd.isna(raw_val)
        eff_val = float(imputed_row[col])
        pct = compute_cohort_percentile(col, eff_val, ref_stats)
        stats = ref_stats[col]
        val_str = format_feature_value(col, eff_val) + (" (KNN-imputed)" if is_imputed else "")
        rows.append(
            {
                "Measurement": FEATURE_SPECS[col]["label"],
                "Patient Value": val_str,
                "Train Percentile": f"{pct:.0f}th" if not np.isnan(pct) else "—",
                "No-Disease Median": format_feature_value(col, stats["median_neg"]),
                "Heart-Disease Median": format_feature_value(col, stats["median_pos"]),
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


# Render the Single-Patient Risk Screener & TreeSHAP Explainer view.
def render() -> None:
    _init_screener_state()
    bundle = get_model_bundle()
    ref_stats = get_train_reference_stats()

    st.title("Patient Risk Screener & TreeSHAP Explainer")
    st.caption(
        "Interactive clinical screening powered by `XGBoost` + `KNNImputer(k=19, distance)` "
        "with patient-level 11-feature TreeSHAP log-odds explanations."
    )

    top_left, top_right = st.columns([3, 3])
    with top_left:
        preset_options = list(PATIENT_PRESETS.keys()) + ["Holdout Test Sample"]
        st.selectbox(
            "Load Clinical Preset or Holdout Sample",
            options=preset_options,
            key="scr_preset",
            on_change=_on_preset_change,
        )
        selected_preset = st.session_state["scr_preset"]
        if selected_preset in PATIENT_PRESETS:
            st.caption(PATIENT_PRESETS[selected_preset]["description"])
        elif selected_preset == "Holdout Test Sample":
            test_df = get_dataset_splits()["test"]
            st.number_input(
                f"Holdout Test Row Index (0–{len(test_df) - 1})",
                min_value=0,
                max_value=len(test_df) - 1,
                step=1,
                key="scr_holdout_idx",
                on_change=_on_holdout_idx_change,
            )
            true_label = st.session_state.get("scr_holdout_true")
            if true_label is not None:
                outcome_text = "Heart Disease (1)" if true_label == 1 else "No Disease (0)"
                st.caption(f"Ground-truth holdout label for row #{st.session_state['scr_holdout_idx']}: **{outcome_text}**")

    with top_right:
        threshold = render_threshold_control("screener", default_threshold=float(bundle["threshold"]))

    patient = _build_patient_dict_from_state()
    pred_df = predict_heart_disease(patient, bundle=bundle, threshold=threshold)
    prob = float(pred_df["probability"].iloc[0])
    tier = classify_risk_tier(prob, threshold)
    shap_df = explain_prediction(patient, bundle=bundle)
    imputed_row = get_imputed_clinical_values(patient, bundle=bundle).iloc[0]

    left_col, right_col = st.columns([5, 7], gap="large")
    with left_col:
        _render_clinical_inputs(imputed_row)

    with right_col:
        with st.container(border=True):
            st.subheader("Screening Assessment")
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Predicted Risk", f"{prob:.1%}", delta=f"{(prob - threshold):+.1%} vs cutoff", delta_color="inverse")
            k2.metric("Risk Tier", tier.short_label)
            k3.metric("Screening Call", "Positive" if tier.screen_positive else "Negative")
            k4.metric("Active Cutoff", f"{threshold:.2f}")

            st.altair_chart(build_risk_tier_bar(prob, threshold), width="stretch")

            if tier.short_label == "Low":
                st.success(f"**{tier.label}** — {tier.guidance}")
            elif tier.short_label == "Borderline":
                st.warning(f"**{tier.label}** — {tier.guidance}")
            else:
                st.error(f"**{tier.label}** — {tier.guidance}")

        with st.container(border=True):
            st.subheader("Patient-Level TreeSHAP Attribution (11 Clinical Features)")
            st.caption(
                "Positive bars (crimson) push predicted log-odds toward heart disease; "
                "negative bars (teal) lower predicted risk. Engineered features (`HR_ratio`, `Oldpeak_pos`) "
                "are rolled back onto their source inputs."
            )
            st.altair_chart(build_patient_shap_chart(shap_df), width="stretch")

            pos_drivers = shap_df[shap_df["shap_value"] > 0].head(3)
            neg_drivers = shap_df[shap_df["shap_value"] < 0].head(3)
            d_left, d_right = st.columns(2)
            with d_left:
                st.markdown("**Top Risk-Elevating Factors**")
                if pos_drivers.empty:
                    st.caption("None for this patient.")
                for _, r in pos_drivers.iterrows():
                    lbl = FEATURE_SPECS[r["feature"]]["label"]
                    val_txt = format_feature_value(r["feature"], r["value"])
                    st.markdown(f"- **{lbl}** (`{val_txt}`): `{r['shap_value']:+.3f}`")
            with d_right:
                st.markdown("**Top Protective Factors**")
                if neg_drivers.empty:
                    st.caption("None for this patient.")
                for _, r in neg_drivers.iterrows():
                    lbl = FEATURE_SPECS[r["feature"]]["label"]
                    val_txt = format_feature_value(r["feature"], r["value"])
                    st.markdown(f"- **{lbl}** (`{val_txt}`): `{r['shap_value']:+.3f}`")

        with st.expander("Patient vs. Training Cohort Context (n = 734)", expanded=False):
            _render_cohort_context_table(patient, imputed_row, ref_stats)


render()

