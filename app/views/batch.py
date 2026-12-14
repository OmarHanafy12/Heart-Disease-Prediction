"""View 2: Batch CSV Upload, Validation, Cohort Scoring & Per-Patient Drill-Down."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from app.charts import (
    build_batch_risk_histogram,
    build_confusion_matrix_fig,
    build_patient_shap_chart,
    build_risk_tier_bar,
)
from app.clinical_meta import (
    REQUIRED_FEATURE_COLS,
    classify_risk_tier,
    render_threshold_control,
    summarize_top_shap_drivers,
    validate_batch_dataframe,
)
from app.state import get_dataset_splits, get_model_bundle
from src.data import TARGET_COL
from src.predict import (
    explain_predictions_batch,
    get_imputed_clinical_values,
    predict_heart_disease,
)


def _build_template_csv() -> bytes:
    sample_rows = pd.DataFrame(
        [
            {
                "PatientID": "PT-001",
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
            {
                "PatientID": "PT-002",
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
            {
                "PatientID": "PT-003",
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
            {
                "PatientID": "PT-004",
                "Age": 58,
                "Sex": "M",
                "ChestPainType": "ASY",
                "RestingBP": 140,
                "Cholesterol": np.nan,
                "FastingBS": 1,
                "RestingECG": "ST",
                "MaxHR": 118,
                "ExerciseAngina": "Y",
                "Oldpeak": 2.2,
                "ST_Slope": "Flat",
            },
            {
                "PatientID": "PT-005",
                "Age": 53,
                "Sex": "F",
                "ChestPainType": "TA",
                "RestingBP": 132,
                "Cholesterol": 240,
                "FastingBS": 0,
                "RestingECG": "LVH",
                "MaxHR": 152,
                "ExerciseAngina": "N",
                "Oldpeak": 0.6,
                "ST_Slope": "Up",
            },
        ]
    )
    return sample_rows.to_csv(index=False).encode("utf-8")


def _load_demo_holdout_df() -> pd.DataFrame:
    test_df = get_dataset_splits()["test"]
    cols = REQUIRED_FEATURE_COLS + [TARGET_COL]
    demo = test_df[cols].copy()
    demo.insert(0, "PatientID", [f"TEST-{i:03d}" for i in range(len(demo))])
    return demo


def _render_ground_truth_panel(scored_df: pd.DataFrame, threshold: float) -> None:
    st.subheader("Ground-Truth Evaluation (Detected `HeartDisease` Column)")
    y_true = scored_df[TARGET_COL].to_numpy(dtype=int)
    y_prob = scored_df["probability"].to_numpy(dtype=float)

    cm_col, kpi_col = st.columns([5, 7], gap="large")
    fig, metrics = build_confusion_matrix_fig(
        y_true,
        y_prob,
        threshold=threshold,
        title=f"Batch Evaluation (thr={threshold:.2f})",
    )
    with cm_col:
        st.pyplot(fig, width="stretch")
    import matplotlib.pyplot as plt

    plt.close(fig)

    with kpi_col:
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Recall", f"{metrics['recall']:.1%}")
        r2.metric("Specificity", f"{metrics['specificity']:.1%}")
        r3.metric("Precision", f"{metrics['precision']:.1%}")
        r4.metric("F1 Score", f"{metrics['f1']:.3f}")

        r5, r6, r7, r8 = st.columns(4)
        r5.metric("ROC-AUC", f"{metrics['roc_auc']:.4f}")
        r6.metric("Accuracy", f"{metrics['accuracy']:.1%}")
        r7.metric("Missed (FN)", f"{metrics['fn']}")
        r8.metric("False Alarms (FP)", f"{metrics['fp']}")


# Render the Batch CSV Upload & Scoring view.
def render() -> None:
    bundle = get_model_bundle()

    st.title("Batch CSV Upload & Cohort Scoring")
    st.caption(
        "Validate and score multi-patient clinical CSVs in one pass, inspect risk-tier distributions, "
        "and drill into per-patient TreeSHAP explanations."
    )

    up_col, demo_col, tpl_col = st.columns([5, 3, 3], vertical_alignment="bottom")
    with up_col:
        uploaded = st.file_uploader(
            "Upload Patient Cohort CSV (11 clinical features; extra ID columns preserved)",
            type=["csv"],
            key="batch_uploader",
        )
    with demo_col:
        if st.button(
            "Load Holdout Test Set (n = 184)",
            key="batch_load_demo",
            width="stretch",
        ):
            st.session_state["batch_use_demo"] = True
    with tpl_col:
        st.download_button(
            "Download CSV Template",
            data=_build_template_csv(),
            file_name="heart_disease_batch_template.csv",
            mime="text/csv",
            key="batch_download_template",
            width="stretch",
        )

    if uploaded is not None:
        st.session_state["batch_use_demo"] = False
        raw_df = pd.read_csv(uploaded)
        source_label = uploaded.name
    elif st.session_state.get("batch_use_demo", False):
        raw_df = _load_demo_holdout_df()
        source_label = "Holdout Test Set (data/processed/test.csv, n = 184)"
    else:
        st.info(
            "Upload a CSV containing the 11 clinical columns (`Age`, `Sex`, `ChestPainType`, "
            "`RestingBP`, `Cholesterol`, `FastingBS`, `RestingECG`, `MaxHR`, `ExerciseAngina`, "
            "`Oldpeak`, `ST_Slope`), or click **Load Holdout Test Set (n = 184)** to try a live batch."
        )
        return

    threshold = render_threshold_control("batch", default_threshold=float(bundle["threshold"]))
    val = validate_batch_dataframe(raw_df)

    if not val["valid"]:
        for err in val["errors"]:
            st.error(err)
        return

    clean_df = val["cleaned_df"]
    has_target = val["has_target"]
    extra_cols = val["extra_cols"]

    if val["warnings"]:
        with st.expander(f"Data Validation & Imputation Notes ({len(val['warnings'])})", expanded=True):
            st.caption(f"Source: **{source_label}** | Validated rows: **{len(clean_df)}**")
            if extra_cols:
                st.caption(f"Preserved extra columns: `{', '.join(extra_cols)}`")
            for warn in val["warnings"]:
                st.warning(warn)

    feature_input = clean_df[REQUIRED_FEATURE_COLS]
    preds = predict_heart_disease(feature_input, bundle=bundle, threshold=threshold)
    shap_matrix, _ = explain_predictions_batch(feature_input, bundle=bundle)
    imputed_df = get_imputed_clinical_values(feature_input, bundle=bundle)

    scored_df = clean_df.copy()
    scored_df["probability"] = preds["probability"].round(4)
    scored_df["prediction"] = preds["prediction"]
    scored_df["risk_tier"] = [
        classify_risk_tier(float(p), threshold).short_label for p in preds["probability"]
    ]
    scored_df["threshold"] = threshold
    scored_df["top_risk_drivers"] = summarize_top_shap_drivers(shap_matrix, top_k=3)

    n_total = len(scored_df)
    n_pos = int((scored_df["prediction"] == 1).sum())
    n_high = int((scored_df["risk_tier"] == "High").sum())
    mean_prob = float(scored_df["probability"].mean())

    st.subheader("Batch Risk Summary")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Patients Scored", f"{n_total}")
    k2.metric("Screen Positive", f"{n_pos} ({n_pos / n_total:.1%})")
    k3.metric("High Risk", f"{n_high} ({n_high / n_total:.1%})")
    k4.metric("Mean Predicted Risk", f"{mean_prob:.1%}")

    st.altair_chart(
        build_batch_risk_histogram(preds["probability"].to_numpy(), threshold),
        width="stretch",
    )

    if has_target:
        with st.container(border=True):
            _render_ground_truth_panel(scored_df, threshold)

    st.subheader("Scored Patient Table & Export")
    filter_options = ["All", "Low", "Borderline", "High"]
    if has_target:
        filter_options += ["False Negatives (Missed)", "False Positives (False Alarms)"]

    f_col, dl_col = st.columns([3, 2], vertical_alignment="bottom")
    with f_col:
        tier_filter = st.selectbox("Filter Rows", options=filter_options, key="batch_row_filter")

    filtered_df = scored_df
    if tier_filter in ("Low", "Borderline", "High"):
        filtered_df = scored_df[scored_df["risk_tier"] == tier_filter]
    elif tier_filter == "False Negatives (Missed)":
        filtered_df = scored_df[(scored_df[TARGET_COL] == 1) & (scored_df["prediction"] == 0)]
    elif tier_filter == "False Positives (False Alarms)":
        filtered_df = scored_df[(scored_df[TARGET_COL] == 0) & (scored_df["prediction"] == 1)]

    with dl_col:
        st.download_button(
            f"Download Scored CSV ({len(scored_df)} rows)",
            data=scored_df.to_csv(index=False).encode("utf-8"),
            file_name="heart_disease_scored_batch.csv",
            mime="text/csv",
            key="batch_download_scored",
            width="stretch",
        )

    st.dataframe(filtered_df, width="stretch", height=320)

    with st.container(border=True):
        st.subheader("Per-Patient TreeSHAP Drill-Down")
        id_col = extra_cols[0] if extra_cols else None
        row_indices = list(range(len(scored_df)))
        row_labels = {
            i: (
                f"Row {i} ({scored_df.iloc[i][id_col]}) — {scored_df.iloc[i]['probability']:.1%} [{scored_df.iloc[i]['risk_tier']}]"
                if id_col is not None
                else f"Row {i} — {scored_df.iloc[i]['probability']:.1%} [{scored_df.iloc[i]['risk_tier']}]"
            )
            for i in row_indices
        }
        selected_i = st.selectbox(
            "Select Patient Row to Inspect",
            options=row_indices,
            format_func=lambda i: row_labels[i],
            key="batch_drill_idx",
        )

        row_raw = clean_df.iloc[selected_i]
        row_prob = float(preds["probability"].iloc[selected_i])
        row_shap_series = shap_matrix.iloc[selected_i]
        row_shap_df = pd.DataFrame(
            {
                "feature": row_shap_series.index,
                "value": [
                    np.nan
                    if (col in ("Cholesterol", "RestingBP") and (pd.isna(row_raw[col]) or row_raw[col] == 0))
                    else row_raw[col]
                    for col in row_shap_series.index
                ],
                "shap_value": row_shap_series.to_numpy(dtype=float),
            }
        ).sort_values("shap_value", key=lambda s: s.abs(), ascending=False)

        imputed_notes = []
        for lab_col, unit in [("Cholesterol", "mg/dL"), ("RestingBP", "mm Hg")]:
            if pd.isna(row_raw[lab_col]) or row_raw[lab_col] == 0:
                imputed_notes.append(
                    f"`{lab_col}` was unrecorded/0 and KNN-imputed to **{imputed_df.iloc[selected_i][lab_col]:.0f} {unit}**"
                )
        if imputed_notes:
            st.info(" | ".join(imputed_notes))

        st.altair_chart(build_risk_tier_bar(row_prob, threshold), width="stretch")
        st.altair_chart(build_patient_shap_chart(row_shap_df), width="stretch")


render()
