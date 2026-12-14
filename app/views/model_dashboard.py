"""View 4: 9-Model CV Benchmark, XGBoost Threshold Explorer, Global TreeSHAP & Subgroup Audit."""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from app.charts import (
    build_calibration_chart,
    build_confusion_matrix_fig,
    build_global_shap_charts,
    build_leaderboard_chart,
    build_pr_curve_chart,
    build_roc_curve_chart,
    build_subgroup_chart,
    build_threshold_sweep_chart,
)
from app.clinical_meta import FEATURE_SPECS, render_threshold_control
from app.state import (
    get_cv_benchmark,
    get_dataset_splits,
    get_holdout_evaluation_cache,
)
from src.data import TARGET_COL
from src.evaluate import evaluate_predictions

LEADERBOARD_METRICS = {
    "ROC-AUC": "roc_auc",
    "PR-AUC": "pr_auc",
    "F1 Score": "f1",
    "Recall (Sensitivity)": "recall",
    "Specificity": "specificity",
    "Brier Score (lower is better)": "brier_score",
}


def _compute_subgroup_table(
    df: pd.DataFrame,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    group_col: str,
    threshold: float,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for grp_val, idx in df.groupby(group_col, observed=False).groups.items():
        pos = np.asarray(list(idx), dtype=int)
        yt = y_true[pos]
        yp = y_prob[pos]
        if len(yt) == 0:
            continue
        has_both_classes = len(np.unique(yt)) == 2
        if has_both_classes:
            m = evaluate_predictions(y_true=yt, y_prob=yp, threshold=threshold, plot=False)
            roc = float(m["roc_auc"])
        else:
            y_pred = (yp >= threshold).astype(int)
            tp = int(((yt == 1) & (y_pred == 1)).sum())
            fn = int(((yt == 1) & (y_pred == 0)).sum())
            tn = int(((yt == 0) & (y_pred == 0)).sum())
            fp = int(((yt == 0) & (y_pred == 1)).sum())
            m = {
                "recall": tp / max(tp + fn, 1),
                "specificity": tn / max(tn + fp, 1),
                "precision": tp / max(tp + fp, 1),
                "f1": (2 * tp) / max(2 * tp + fp + fn, 1),
            }
            roc = float("nan")

        obs_rate = float(yt.mean())
        mean_pred = float(yp.mean())
        rows.append(
            {
                group_col: str(grp_val),
                "n": int(len(yt)),
                "observed_rate": obs_rate,
                "mean_pred_prob": mean_pred,
                "calibration_gap": mean_pred - obs_rate,
                "recall": float(m["recall"]),
                "specificity": float(m["specificity"]),
                "precision": float(m["precision"]),
                "f1": float(m["f1"]),
                "roc_auc": roc,
            }
        )
    return pd.DataFrame(rows)


def _get_split_eval_arrays(
    split_choice: str,
    holdout_cache: dict[str, Any],
    bench: dict[str, Any],
    splits: dict[str, Any],
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, str]:
    if split_choice.startswith("Holdout"):
        df = holdout_cache["X_test"].reset_index(drop=True)
        return df, holdout_cache["y_test"], holdout_cache["y_prob"], "Holdout Test (n = 184)"
    train_df = splits["train"].reset_index(drop=True)
    y_train = train_df[TARGET_COL].to_numpy(dtype=int)
    oof_prob = np.asarray(bench["xgb_oof_prob"], dtype=float)
    return train_df, y_train, oof_prob, "5-Fold OOF CV (n = 734)"


# Render the Model Evaluation & 9-Model Benchmark Dashboard view.
def render() -> None:
    bench = get_cv_benchmark()
    holdout_cache = get_holdout_evaluation_cache()
    splits = get_dataset_splits()

    st.title("Model Evaluation & 9-Model Benchmark Dashboard")
    st.caption(
        "Cross-validation comparison across 9 classification/clustering architectures (`train.csv`, 5-fold OOF), "
        "interactive threshold analysis, global TreeSHAP attributions, and subgroup audit."
    )

    tab_bench, tab_thresh, tab_shap, tab_subgrp = st.tabs(
        [
            "9-Model CV Leaderboard",
            "XGBoost Threshold & Curves",
            "Global TreeSHAP (Holdout)",
            "Subgroup Audit (Sex & Age)",
        ]
    )

    with tab_bench:
        lb_df = pd.DataFrame(bench["leaderboard"])
        sel_label = st.selectbox(
            "Sort & Visualize Metric",
            options=list(LEADERBOARD_METRICS.keys()),
            key="eval_lb_metric",
        )
        metric_col = LEADERBOARD_METRICS[sel_label]
        st.altair_chart(build_leaderboard_chart(lb_df, metric_col), width="stretch")

        display_cols = [
            "rank",
            "model",
            "roc_auc",
            "pr_auc",
            "f1",
            "recall",
            "specificity",
            "precision",
            "accuracy",
            "brier_score",
            "log_loss",
            "fold_auc_mean",
            "fold_auc_std",
        ]
        avail_cols = [c for c in display_cols if c in lb_df.columns]
        st.dataframe(
            lb_df[avail_cols].style.format(
                {
                    c: "{:.4f}"
                    for c in avail_cols
                    if c not in ("rank", "model")
                }
            ),
            hide_index=True,
            width="stretch",
        )

        with st.expander("Cholesterol Imputer Ablation (5-Fold Reconstruction & 9-Model Mean AUC)", expanded=False):
            imp_df = pd.DataFrame(bench["imputer_ablation"])
            st.dataframe(imp_df, hide_index=True, width="stretch")

    with tab_thresh:
        split_choice = st.radio(
            "Evaluation Split",
            options=[
                "Holdout Test (test.csv, n = 184)",
                "5-Fold Out-of-Fold CV (train.csv, n = 734)",
            ],
            horizontal=True,
            key="eval_split_choice",
        )
        threshold = render_threshold_control(
            "eval", default_threshold=float(bench["default_threshold"])
        )

        _, y_true, y_prob, split_tag = _get_split_eval_arrays(
            split_choice, holdout_cache, bench, splits
        )
        m_ref = evaluate_predictions(y_true=y_true, y_prob=y_prob, threshold=0.50, plot=False)
        fig, m_act = build_confusion_matrix_fig(
            y_true,
            y_prob,
            threshold=threshold,
            title=f"XGBoost — {split_tag} (thr={threshold:.2f})",
        )

        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Recall (Sensitivity)", f"{m_act['recall']:.1%}", delta=f"{(m_act['recall'] - m_ref['recall']):+.1%} vs 0.50")
        r2.metric("Specificity", f"{m_act['specificity']:.1%}", delta=f"{(m_act['specificity'] - m_ref['specificity']):+.1%} vs 0.50")
        r3.metric("Precision", f"{m_act['precision']:.1%}", delta=f"{(m_act['precision'] - m_ref['precision']):+.1%} vs 0.50")
        r4.metric("F1 Score", f"{m_act['f1']:.4f}", delta=f"{(m_act['f1'] - m_ref['f1']):+.4f} vs 0.50")

        r5, r6, r7, r8 = st.columns(4)
        r5.metric("ROC-AUC", f"{m_act['roc_auc']:.4f}")
        r6.metric("Brier Score", f"{m_act['brier_score']:.4f}")
        r7.metric("Missed Cases (FN)", f"{m_act['fn']}", delta=f"{m_act['fn'] - m_ref['fn']:+d} vs 0.50", delta_color="inverse")
        r8.metric("False Alarms (FP)", f"{m_act['fp']}", delta=f"{m_act['fp'] - m_ref['fp']:+d} vs 0.50", delta_color="inverse")

        cm_col, sweep_col = st.columns([5, 7], gap="large")
        with cm_col:
            st.pyplot(fig, width="stretch")
        plt.close(fig)
        with sweep_col:
            st.altair_chart(
                build_threshold_sweep_chart(y_true, y_prob, threshold),
                width="stretch",
            )

        c1, c2, c3 = st.columns(3)
        with c1:
            st.altair_chart(build_roc_curve_chart(y_true, y_prob, threshold), width="stretch")
        with c2:
            st.altair_chart(build_pr_curve_chart(y_true, y_prob, threshold), width="stretch")
        with c3:
            st.altair_chart(build_calibration_chart(y_true, y_prob), width="stretch")

    with tab_shap:
        shap_df = holdout_cache["shap_df"]
        X_test = holdout_cache["X_test"]
        imp_chart, spread_chart = build_global_shap_charts(shap_df, X_test)
        sl, sr = st.columns([5, 7], gap="large")
        with sl:
            st.altair_chart(imp_chart, width="stretch")
        with sr:
            st.altair_chart(spread_chart, width="stretch")

        summary = pd.DataFrame(
            {
                "Feature": [FEATURE_SPECS[c]["label"] for c in shap_df.columns],
                "Column": list(shap_df.columns),
                "Mean |SHAP| (log-odds)": shap_df.abs().mean(axis=0).round(4).values,
                "Mean Signed SHAP": shap_df.mean(axis=0).round(4).values,
                "Max |SHAP|": shap_df.abs().max(axis=0).round(4).values,
            }
        ).sort_values("Mean |SHAP| (log-odds)", ascending=False)
        st.dataframe(summary, hide_index=True, width="stretch")

    with tab_subgrp:
        sub_split = st.radio(
            "Subgroup Audit Split",
            options=[
                "Holdout Test (test.csv, n = 184)",
                "5-Fold Out-of-Fold CV (train.csv, n = 734)",
            ],
            horizontal=True,
            key="subgrp_split_choice",
        )
        sub_thr = render_threshold_control(
            "subgrp", default_threshold=float(bench["default_threshold"])
        )
        df_eval, y_eval, prob_eval, _ = _get_split_eval_arrays(
            sub_split, holdout_cache, bench, splits
        )
        df_eval = df_eval.copy()
        df_eval["Age Group"] = pd.cut(
            df_eval["Age"],
            bins=[0, 49, 60, 120],
            labels=["< 50 yrs", "50–60 yrs", "> 60 yrs"],
        )

        sex_tbl = _compute_subgroup_table(
            df_eval, y_eval, prob_eval, group_col="Sex", threshold=sub_thr
        )
        age_tbl = _compute_subgroup_table(
            df_eval, y_eval, prob_eval, group_col="Age Group", threshold=sub_thr
        )

        sub_fmt = {
            "observed_rate": "{:.1%}",
            "mean_pred_prob": "{:.1%}",
            "calibration_gap": "{:+.1%}",
            "recall": "{:.1%}",
            "specificity": "{:.1%}",
            "precision": "{:.1%}",
            "f1": "{:.3f}",
            "roc_auc": "{:.4f}",
        }
        s_col, a_col = st.columns(2, gap="large")
        for col_widget, title_txt, group_col, tbl in [
            (s_col, "Performance & Calibration by Sex", "Sex", sex_tbl),
            (a_col, "Performance & Calibration by Age Group", "Age Group", age_tbl),
        ]:
            with col_widget:
                st.subheader(title_txt)
                st.altair_chart(build_subgroup_chart(tbl, group_col), width="stretch")
                st.dataframe(tbl.style.format(sub_fmt), hide_index=True, width="stretch")


render()
