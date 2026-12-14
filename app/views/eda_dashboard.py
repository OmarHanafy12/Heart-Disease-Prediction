"""View 3: Leak-Free Cohort EDA & Dataset Quality Dashboard."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from app.charts import (
    build_bivariate_chart,
    build_categorical_rate_chart,
    build_correlation_charts,
    build_eda_distribution_chart,
    build_mnar_comparison_chart,
)
from app.clinical_meta import FEATURE_SPECS
from app.state import get_dataset_splits
from src.data import TARGET_COL

SPLIT_OPTIONS = {
    "Training Split — Leak-Free Default (n = 734)": "train",
    "Holdout Test Split (n = 184)": "test",
    "Full Cleaned Dataset (n = 918)": "full",
}

BIVARIATE_PRESETS = {
    "Age vs. MaxHR (Chronotropic Index)": ("Age", "MaxHR"),
    "ST_Slope vs. Oldpeak (ST Depression)": ("ST_Slope", "Oldpeak"),
    "ChestPainType vs. MaxHR": ("ChestPainType", "MaxHR"),
    "Custom Axis Selection": None,
}


def _apply_eda_filters(df: pd.DataFrame) -> pd.DataFrame:
    with st.container(border=True):
        st.markdown("**Cohort Slice Filters**")
        c1, c2, c3, c4 = st.columns([2, 3, 3, 2])
        with c1:
            sex_opt = st.radio(
                "Biological Sex",
                options=["All", "M", "F"],
                horizontal=True,
                key="eda_sex_filter",
            )
        with c2:
            min_age, max_age = int(df["Age"].min()), int(df["Age"].max())
            age_range = st.slider(
                "Age Range",
                min_value=min_age,
                max_value=max_age,
                value=(min_age, max_age),
                key="eda_age_filter",
            )
        with c3:
            cp_all = sorted(df["ChestPainType"].dropna().unique().tolist())
            cp_sel = st.multiselect(
                "Chest Pain Types",
                options=cp_all,
                default=cp_all,
                key="eda_cp_filter",
            )
        with c4:
            outcome_opt = st.selectbox(
                "Outcome Filter",
                options=["All", "Heart Disease (1)", "No Disease (0)"],
                key="eda_outcome_filter",
            )

    mask = (df["Age"] >= age_range[0]) & (df["Age"] <= age_range[1])
    if sex_opt != "All":
        mask &= df["Sex"] == sex_opt
    if cp_sel:
        mask &= df["ChestPainType"].isin(cp_sel)
    else:
        mask &= False
    if outcome_opt == "Heart Disease (1)":
        mask &= df[TARGET_COL] == 1
    elif outcome_opt == "No Disease (0)":
        mask &= df[TARGET_COL] == 0
    return df.loc[mask].copy()


def _numeric_summary_by_class(df: pd.DataFrame, col: str) -> pd.DataFrame:
    rows = []
    for label, subset in [
        ("Overall Cohort", df),
        ("No Disease (0)", df[df[TARGET_COL] == 0]),
        ("Heart Disease (1)", df[df[TARGET_COL] == 1]),
    ]:
        s = subset[col].dropna()
        rows.append(
            {
                "Group": label,
                "Non-Null n": int(len(s)),
                "Missing": int(subset[col].isna().sum()),
                "Mean": round(float(s.mean()), 2) if len(s) else np.nan,
                "SD": round(float(s.std(ddof=1)), 2) if len(s) > 1 else np.nan,
                "Median": round(float(s.median()), 2) if len(s) else np.nan,
                "IQR (25%–75%)": (
                    f"{s.quantile(0.25):.1f} – {s.quantile(0.75):.1f}" if len(s) else "—"
                ),
            }
        )
    return pd.DataFrame(rows)


# Render the Cohort EDA & Dataset Quality Dashboard view.
def render() -> None:
    splits = get_dataset_splits()

    st.title("Cohort EDA & Dataset Quality Dashboard")
    st.caption(
        "Exploratory analysis defaulting to the leak-free training split (`train.csv`, n = 734) "
        "used for feature engineering and model selection."
    )

    split_label = st.selectbox(
        "Dataset Split",
        options=list(SPLIT_OPTIONS.keys()),
        index=0,
        key="eda_split_select",
        help="Defaults to train.csv so exploratory insights remain strictly separated from holdout test data unless toggled.",
    )
    base_df = splits[SPLIT_OPTIONS[split_label]]
    filtered_df = _apply_eda_filters(base_df)

    if filtered_df.empty:
        st.warning("No patients match the selected cohort filters. Adjust the filters above.")
        return

    n_filt = len(filtered_df)
    n_base = len(base_df)
    pos_rate = float(filtered_df[TARGET_COL].mean())
    med_age = float(filtered_df["Age"].median())
    iqr_age = float(filtered_df["Age"].quantile(0.75) - filtered_df["Age"].quantile(0.25))
    male_pct = float((filtered_df["Sex"] == "M").mean())
    chol_miss_pct = float(filtered_df["Cholesterol"].isna().mean())

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Cohort Size", f"{n_filt}", delta=f"{n_filt / n_base:.0%} of split", delta_color="off")
    k2.metric("Heart Disease Rate", f"{pos_rate:.1%}")
    k3.metric("Median Age (IQR)", f"{med_age:.0f} yrs", delta=f"IQR {iqr_age:.0f} yrs", delta_color="off")
    k4.metric("Male / Female", f"{male_pct:.0%} / {1 - male_pct:.0%}")
    k5.metric("Missing Cholesterol", f"{chol_miss_pct:.1%}")

    with st.container(border=True):
        mnar_text, mnar_chart = st.columns([6, 6], gap="large")
        with mnar_text:
            st.subheader("Data Quality Audit: Cholesterol Missing-Not-At-Random (MNAR)")
            chol_miss_df = filtered_df[filtered_df["Cholesterol"].isna()]
            chol_obs_df = filtered_df[filtered_df["Cholesterol"].notna()]
            miss_rate = f"{chol_miss_df[TARGET_COL].mean():.1%}" if len(chol_miss_df) else "N/A"
            obs_rate = f"{chol_obs_df[TARGET_COL].mean():.1%}" if len(chol_obs_df) else "N/A"
            st.markdown(
                f"Physiologically impossible zeros (`Cholesterol == 0`, `RestingBP == 0`) are recoded to `NaN`. "
                f"In this slice, patients missing `Cholesterol` (`n = {len(chol_miss_df)}`) have a **{miss_rate}** "
                f"heart-disease rate vs. **{obs_rate}** when observed (`n = {len(chol_obs_df)}`). "
                f"This reflects merged UCI hospital cohorts; distance-weighted `KNNImputer(k=19)` reconstructs "
                f"missing labs so clinical users leaving Cholesterol blank aren't penalized by cohort artifacts."
            )
        with mnar_chart:
            st.altair_chart(build_mnar_comparison_chart(filtered_df), width="stretch")

    tab_num, tab_cat, tab_biv, tab_corr = st.tabs(
        [
            "Continuous & Engineered Distributions",
            "Categorical & Binary Risk Rates",
            "2D Feature Interaction Explorer",
            "Correlation Analysis",
        ]
    )

    with tab_num:
        cont_choices = ["Age", "MaxHR", "Oldpeak", "RestingBP", "Cholesterol", "HR_ratio"]
        sel_cont = st.selectbox(
            "Select Continuous / Engineered Feature",
            options=cont_choices,
            format_func=lambda c: f"{FEATURE_SPECS[c]['label']} ({c})",
            key="eda_cont_feat",
        )
        st.altair_chart(build_eda_distribution_chart(filtered_df, sel_cont), width="stretch")
        st.dataframe(_numeric_summary_by_class(filtered_df, sel_cont), hide_index=True, width="stretch")

    with tab_cat:
        cat_choices = ["ST_Slope", "ChestPainType", "ExerciseAngina", "FastingBS", "Sex", "RestingECG"]
        sel_cat = st.selectbox(
            "Select Categorical / Binary Feature",
            options=cat_choices,
            format_func=lambda c: f"{FEATURE_SPECS[c]['label']} ({c})",
            key="eda_cat_feat",
        )
        rate_chart, count_chart = build_categorical_rate_chart(filtered_df, sel_cat)
        c_left, c_right = st.columns(2)
        with c_left:
            st.altair_chart(rate_chart, width="stretch")
        with c_right:
            st.altair_chart(count_chart, width="stretch")

    with tab_biv:
        all_plot_cols = [
            "Age",
            "MaxHR",
            "Oldpeak",
            "RestingBP",
            "Cholesterol",
            "HR_ratio",
            "ST_Slope",
            "ChestPainType",
            "ExerciseAngina",
            "Sex",
            "FastingBS",
            "RestingECG",
        ]
        preset_name = st.selectbox(
            "Interaction View",
            options=list(BIVARIATE_PRESETS.keys()),
            key="eda_biv_preset",
        )
        preset_pair = BIVARIATE_PRESETS[preset_name]
        if preset_pair is not None:
            x_col, y_col = preset_pair
        else:
            bx, by = st.columns(2)
            with bx:
                x_col = st.selectbox("X-Axis Feature", options=all_plot_cols, index=0, key="eda_biv_x")
            with by:
                y_col = st.selectbox("Y-Axis Feature", options=all_plot_cols, index=1, key="eda_biv_y")

        st.altair_chart(build_bivariate_chart(filtered_df, x_col, y_col), width="stretch")

    with tab_corr:
        target_corr_chart, heatmap_chart = build_correlation_charts(filtered_df)
        cl, cr = st.columns(2)
        with cl:
            st.altair_chart(target_corr_chart, width="stretch")
        with cr:
            st.altair_chart(heatmap_chart, width="stretch")


render()
