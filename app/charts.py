"""Reusable Altair and Matplotlib chart builders for the Heart Disease Streamlit app."""

from __future__ import annotations

from typing import Any

import altair as alt
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve

from app.clinical_meta import (
    COLOR_BORDERLINE,
    COLOR_HIGH,
    COLOR_LOW,
    COLOR_NEGATIVE_CLASS,
    COLOR_POSITIVE_CLASS,
    COLOR_PRIMARY,
    COLOR_SLATE,
    FEATURE_SPECS,
    classify_risk_tier,
    format_feature_value,
)
from src.data import TARGET_COL
from src.evaluate import evaluate_predictions, plot_confusion_matrix_heatmap


def _style_chart(chart: alt.Chart | alt.LayerChart, *, height: int | None = None) -> Any:
    if height is not None:
        chart = chart.properties(height=height)
    return chart.configure_view(strokeOpacity=0).configure_axis(gridOpacity=0.25)


# Build a 3-tier horizontal risk probability bar with active cutoff marker and patient indicator.
def build_risk_tier_bar(probability: float, threshold: float) -> alt.LayerChart:
    high_cutoff = max(0.65, float(threshold))
    tier = classify_risk_tier(probability, threshold)

    bands = [
        {"tier": "Low Risk", "start": 0.0, "end": float(threshold), "color": COLOR_LOW},
        {
            "tier": "Borderline (+)",
            "start": float(threshold),
            "end": high_cutoff,
            "color": COLOR_BORDERLINE,
        },
        {"tier": "High Risk (+)", "start": high_cutoff, "end": 1.0, "color": COLOR_HIGH},
    ]
    bands_df = pd.DataFrame([b for b in bands if b["end"] > b["start"]])

    band_layer = (
        alt.Chart(bands_df)
        .mark_bar(height=28, opacity=0.28)
        .encode(
            x=alt.X(
                "start:Q",
                scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format=".0%", title="Predicted Heart Disease Risk Probability"),
            ),
            x2="end:Q",
            color=alt.Color("color:N", scale=None, legend=None),
            tooltip=[
                alt.Tooltip("tier:N", title="Risk Tier"),
                alt.Tooltip("start:Q", title="Range Start", format=".0%"),
                alt.Tooltip("end:Q", title="Range End", format=".0%"),
            ],
        )
    )

    thr_df = pd.DataFrame([{"x": float(threshold), "label": f"Cutoff {threshold:.0%}"}])
    thr_rule = (
        alt.Chart(thr_df)
        .mark_rule(strokeDash=[5, 4], strokeWidth=2, color="#334155")
        .encode(x="x:Q", tooltip=[alt.Tooltip("x:Q", title="Active Cutoff", format=".2f")])
    )
    thr_text = (
        alt.Chart(thr_df)
        .mark_text(dy=-22, fontSize=11, fontWeight="bold", color="#334155")
        .encode(x="x:Q", text="label:N")
    )

    pt_df = pd.DataFrame(
        [
            {
                "prob": float(probability),
                "tier": tier.label,
                "label": f"Patient: {probability:.1%}",
            }
        ]
    )
    pt_rule = (
        alt.Chart(pt_df)
        .mark_rule(strokeWidth=3.5, color=tier.color)
        .encode(x="prob:Q")
    )
    pt_dot = (
        alt.Chart(pt_df)
        .mark_point(size=140, filled=True, color=tier.color)
        .encode(
            x="prob:Q",
            tooltip=[
                alt.Tooltip("prob:Q", title="Predicted Risk", format=".1%"),
                alt.Tooltip("tier:N", title="Classification"),
            ],
        )
    )
    pt_label = (
        alt.Chart(pt_df)
        .mark_text(
            dy=24,
            fontSize=12,
            fontWeight="bold",
            color=tier.color,
            align="right" if probability > 0.82 else ("left" if probability < 0.18 else "center"),
        )
        .encode(x="prob:Q", text="label:N")
    )

    return _style_chart(
        alt.layer(band_layer, thr_rule, thr_text, pt_rule, pt_dot, pt_label).properties(height=105)
    )


# Build a diverging horizontal bar chart of the 11 aggregated TreeSHAP feature contributions.
def build_patient_shap_chart(shap_df: pd.DataFrame) -> alt.LayerChart:
    df = shap_df.copy()
    df["feature_label"] = df["feature"].map(
        lambda c: FEATURE_SPECS.get(c, {}).get("label", c)
    )
    df["formatted_value"] = [
        format_feature_value(f, v) for f, v in zip(df["feature"], df["value"])
    ]
    df["display_label"] = df["feature_label"] + ": " + df["formatted_value"]
    df["direction"] = np.where(
        df["shap_value"] >= 0, "Increases Risk (+)", "Decreases Risk (-)"
    )
    df["abs_shap"] = df["shap_value"].abs()
    order = df.sort_values("abs_shap", ascending=False)["display_label"].tolist()

    bars = (
        alt.Chart(df)
        .mark_bar(cornerRadiusEnd=3)
        .encode(
            y=alt.Y("display_label:N", sort=order, title=None),
            x=alt.X("shap_value:Q", title="TreeSHAP Contribution (log-odds)"),
            color=alt.Color(
                "direction:N",
                scale=alt.Scale(
                    domain=["Increases Risk (+)", "Decreases Risk (-)"],
                    range=[COLOR_HIGH, COLOR_LOW],
                ),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=[
                alt.Tooltip("feature_label:N", title="Clinical Feature"),
                alt.Tooltip("formatted_value:N", title="Observed / Imputed Input"),
                alt.Tooltip("shap_value:Q", title="SHAP (log-odds)", format="+.3f"),
            ],
        )
    )
    zero_rule = alt.Chart(pd.DataFrame([{"x": 0.0}])).mark_rule(color="#64748B").encode(x="x:Q")
    return _style_chart(alt.layer(bars, zero_rule), height=360)


# Build a binned probability histogram colored by clinical risk tier for batch scoring.
def build_batch_risk_histogram(probs: np.ndarray, threshold: float) -> alt.LayerChart:
    df = pd.DataFrame(
        {
            "probability": probs,
            "risk_tier": [classify_risk_tier(float(p), threshold).short_label for p in probs],
        }
    )
    hist = (
        alt.Chart(df)
        .mark_bar(opacity=0.88)
        .encode(
            x=alt.X(
                "probability:Q",
                bin=alt.Bin(step=0.05, extent=[0, 1]),
                title="Predicted Risk Probability",
                axis=alt.Axis(format=".0%"),
            ),
            y=alt.Y("count():Q", title="Patients"),
            color=alt.Color(
                "risk_tier:N",
                scale=alt.Scale(
                    domain=["Low", "Borderline", "High"],
                    range=[COLOR_LOW, COLOR_BORDERLINE, COLOR_HIGH],
                ),
                legend=alt.Legend(orient="top", title="Risk Tier"),
            ),
            tooltip=[alt.Tooltip("risk_tier:N", title="Tier"), alt.Tooltip("count():Q", title="Count")],
        )
    )
    rule = (
        alt.Chart(pd.DataFrame([{"x": float(threshold)}]))
        .mark_rule(strokeDash=[5, 4], strokeWidth=2, color="#334155")
        .encode(x="x:Q")
    )
    return _style_chart(alt.layer(hist, rule), height=260)


# Render a 2x2 confusion matrix figure using src/evaluate.py and return (Figure, metrics_dict).
def build_confusion_matrix_fig(
    y_true,
    y_prob,
    *,
    threshold: float,
    title: str = "XGBoost",
) -> tuple[plt.Figure, dict[str, Any]]:
    metrics = evaluate_predictions(
        y_true=y_true,
        y_prob=y_prob,
        model_name=title,
        threshold=threshold,
        plot=False,
    )
    cm = np.array([[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]], dtype=int)
    fig, ax = plt.subplots(figsize=(4.6, 3.8), layout="constrained")
    plot_confusion_matrix_heatmap(cm, metrics=metrics, cmap="Blues", ax=ax)
    return fig, metrics


# Build an interactive threshold sweep chart (Recall, Specificity, Precision, F1 across 0.05–0.95).
def build_threshold_sweep_chart(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    active_threshold: float,
) -> alt.LayerChart:
    thresholds = np.round(np.linspace(0.05, 0.95, 91), 2)
    rows: list[dict[str, Any]] = []
    for thr in thresholds:
        m = evaluate_predictions(y_true=y_true, y_prob=y_prob, threshold=float(thr), plot=False)
        for key, label in [
            ("recall", "Recall (Sensitivity)"),
            ("specificity", "Specificity"),
            ("precision", "Precision"),
            ("f1", "F1 Score"),
        ]:
            rows.append({"threshold": float(thr), "metric": label, "value": float(m[key])})

    sweep_df = pd.DataFrame(rows)
    lines = (
        alt.Chart(sweep_df)
        .mark_line(strokeWidth=2.3)
        .encode(
            x=alt.X("threshold:Q", title="Decision Threshold", scale=alt.Scale(domain=[0.05, 0.95])),
            y=alt.Y("value:Q", title="Score", scale=alt.Scale(domain=[0.0, 1.02])),
            color=alt.Color(
                "metric:N",
                scale=alt.Scale(
                    domain=["Recall (Sensitivity)", "Specificity", "Precision", "F1 Score"],
                    range=[COLOR_HIGH, COLOR_LOW, "#2563EB", COLOR_BORDERLINE],
                ),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=[
                alt.Tooltip("threshold:Q", title="Threshold", format=".2f"),
                alt.Tooltip("metric:N", title="Metric"),
                alt.Tooltip("value:Q", title="Value", format=".3f"),
            ],
        )
    )
    active_rule = (
        alt.Chart(pd.DataFrame([{"x": float(active_threshold)}]))
        .mark_rule(strokeDash=[5, 4], strokeWidth=2, color="#0F172A")
        .encode(x="x:Q")
    )
    default_rule = (
        alt.Chart(pd.DataFrame([{"x": 0.34}]))
        .mark_rule(strokeDash=[2, 3], strokeWidth=1.5, color="#64748B")
        .encode(x="x:Q")
    )
    return _style_chart(alt.layer(lines, default_rule, active_rule), height=320)


# Build an interactive ROC curve with operating point highlighted at active_threshold.
def build_roc_curve_chart(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    active_threshold: float,
) -> alt.LayerChart:
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_df = pd.DataFrame({"fpr": fpr, "tpr": tpr})
    m = evaluate_predictions(y_true=y_true, y_prob=y_prob, threshold=active_threshold, plot=False)
    op_df = pd.DataFrame(
        [
            {
                "fpr": float(1.0 - m["specificity"]),
                "tpr": float(m["recall"]),
                "label": f"thr={active_threshold:.2f} (TPR={m['recall']:.2f}, FPR={1-m['specificity']:.2f})",
            }
        ]
    )

    curve = (
        alt.Chart(roc_df)
        .mark_line(strokeWidth=2.5, color=COLOR_PRIMARY)
        .encode(
            x=alt.X("fpr:Q", title="False Positive Rate (1 - Specificity)", scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("tpr:Q", title="True Positive Rate (Recall)", scale=alt.Scale(domain=[0, 1])),
            tooltip=[
                alt.Tooltip("fpr:Q", title="FPR", format=".3f"),
                alt.Tooltip("tpr:Q", title="TPR", format=".3f"),
            ],
        )
    )
    diag = (
        alt.Chart(pd.DataFrame([{"x": 0, "y": 0}, {"x": 1, "y": 1}]))
        .mark_line(strokeDash=[4, 4], color="#94A3B8")
        .encode(x="x:Q", y="y:Q")
    )
    op_pt = (
        alt.Chart(op_df)
        .mark_point(size=120, filled=True, color=COLOR_HIGH)
        .encode(
            x="fpr:Q",
            y="tpr:Q",
            tooltip=[alt.Tooltip("label:N", title="Operating Point")],
        )
    )
    return _style_chart(alt.layer(diag, curve, op_pt).properties(title=f"ROC Curve (AUC = {m['roc_auc']:.4f})"), height=270)


# Build an interactive Precision-Recall curve with operating point highlighted at active_threshold.
def build_pr_curve_chart(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    active_threshold: float,
) -> alt.LayerChart:
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    pr_df = pd.DataFrame({"recall": recall, "precision": precision})
    m = evaluate_predictions(y_true=y_true, y_prob=y_prob, threshold=active_threshold, plot=False)
    prevalence = float(np.mean(y_true))
    op_df = pd.DataFrame(
        [
            {
                "recall": float(m["recall"]),
                "precision": float(m["precision"]),
                "label": f"thr={active_threshold:.2f} (Rec={m['recall']:.2f}, Prec={m['precision']:.2f})",
            }
        ]
    )

    curve = (
        alt.Chart(pr_df)
        .mark_line(strokeWidth=2.5, color="#2563EB")
        .encode(
            x=alt.X("recall:Q", title="Recall", scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("precision:Q", title="Precision", scale=alt.Scale(domain=[0, 1])),
            tooltip=[
                alt.Tooltip("recall:Q", title="Recall", format=".3f"),
                alt.Tooltip("precision:Q", title="Precision", format=".3f"),
            ],
        )
    )
    base = (
        alt.Chart(pd.DataFrame([{"y": prevalence}]))
        .mark_rule(strokeDash=[4, 4], color="#94A3B8")
        .encode(y="y:Q")
    )
    op_pt = (
        alt.Chart(op_df)
        .mark_point(size=120, filled=True, color=COLOR_HIGH)
        .encode(x="recall:Q", y="precision:Q", tooltip=[alt.Tooltip("label:N", title="Operating Point")])
    )
    return _style_chart(alt.layer(base, curve, op_pt).properties(title=f"Precision-Recall Curve (AP = {m['pr_auc']:.4f})"), height=270)


# Build a reliability/calibration curve across quantile probability bins.
def build_calibration_chart(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    n_bins: int = 8,
) -> alt.LayerChart:
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=n_bins, strategy="quantile")
    cal_df = pd.DataFrame({"mean_predicted": prob_pred, "fraction_positive": prob_true})
    brier = evaluate_predictions(y_true=y_true, y_prob=y_prob, plot=False)["brier_score"]

    diag = (
        alt.Chart(pd.DataFrame([{"x": 0, "y": 0}, {"x": 1, "y": 1}]))
        .mark_line(strokeDash=[4, 4], color="#94A3B8")
        .encode(x="x:Q", y="y:Q")
    )
    line = (
        alt.Chart(cal_df)
        .mark_line(point=alt.OverlayMarkDef(size=75, filled=True), strokeWidth=2.4, color=COLOR_BORDERLINE)
        .encode(
            x=alt.X("mean_predicted:Q", title="Mean Predicted Probability", scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("fraction_positive:Q", title="Observed Positive Rate", scale=alt.Scale(domain=[0, 1])),
            tooltip=[
                alt.Tooltip("mean_predicted:Q", title="Predicted", format=".3f"),
                alt.Tooltip("fraction_positive:Q", title="Observed", format=".3f"),
            ],
        )
    )
    return _style_chart(alt.layer(diag, line).properties(title=f"Calibration Curve (Brier = {brier:.4f})"), height=270)


# Build a ranked 9-model CV comparison bar chart (with optional fold-AUC SD whiskers).
def build_leaderboard_chart(leaderboard_df: pd.DataFrame, metric: str) -> alt.LayerChart | alt.Chart:
    df = leaderboard_df.copy()
    ascending = metric in ("brier_score", "log_loss")
    df = df.sort_values(metric, ascending=ascending).reset_index(drop=True)
    order = df["model"].tolist()
    df["highlight"] = np.where(df["model"] == "XGBoost", "Production (XGBoost)", "Candidate")

    bars = (
        alt.Chart(df)
        .mark_bar(cornerRadiusEnd=3)
        .encode(
            y=alt.Y("model:N", sort=order, title=None),
            x=alt.X(f"{metric}:Q", title=metric.replace("_", " ").upper()),
            color=alt.Color(
                "highlight:N",
                scale=alt.Scale(
                    domain=["Production (XGBoost)", "Candidate"],
                    range=[COLOR_PRIMARY, "#64748B"],
                ),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=[
                alt.Tooltip("rank:Q", title="Rank"),
                alt.Tooltip("model:N", title="Model"),
                alt.Tooltip("roc_auc:Q", title="ROC-AUC", format=".4f"),
                alt.Tooltip("pr_auc:Q", title="PR-AUC", format=".4f"),
                alt.Tooltip("f1:Q", title="F1", format=".4f"),
                alt.Tooltip("recall:Q", title="Recall", format=".4f"),
                alt.Tooltip("brier_score:Q", title="Brier", format=".4f"),
            ],
        )
    )
    if metric == "roc_auc" and {"fold_auc_mean", "fold_auc_std"}.issubset(df.columns):
        df["auc_lo"] = df["fold_auc_mean"] - df["fold_auc_std"]
        df["auc_hi"] = df["fold_auc_mean"] + df["fold_auc_std"]
        whiskers = (
            alt.Chart(df)
            .mark_rule(strokeWidth=1.8, color="#0F172A")
            .encode(y=alt.Y("model:N", sort=order), x="auc_lo:Q", x2="auc_hi:Q")
        )
        return _style_chart(alt.layer(bars, whiskers), height=320)
    return _style_chart(bars, height=320)


# Build global Mean |SHAP| bar ranking and per-patient SHAP direction strip plot across holdout rows.
def build_global_shap_charts(
    shap_df: pd.DataFrame,
    feature_df: pd.DataFrame,
) -> tuple[alt.Chart, alt.LayerChart]:
    mean_abs = (
        shap_df.abs()
        .mean(axis=0)
        .sort_values(ascending=False)
        .rename_axis("feature")
        .reset_index(name="mean_abs_shap")
    )
    mean_abs["feature_label"] = mean_abs["feature"].map(
        lambda c: FEATURE_SPECS.get(c, {}).get("label", c)
    )
    order = mean_abs["feature_label"].tolist()

    imp_chart = _style_chart(
        alt.Chart(mean_abs)
        .mark_bar(color=COLOR_PRIMARY, cornerRadiusEnd=3)
        .encode(
            y=alt.Y("feature_label:N", sort=order, title=None),
            x=alt.X("mean_abs_shap:Q", title="Mean |SHAP| (log-odds)"),
            tooltip=[
                alt.Tooltip("feature_label:N", title="Feature"),
                alt.Tooltip("mean_abs_shap:Q", title="Mean |SHAP|", format=".4f"),
            ],
        )
        .properties(title="Global Feature Importance (Mean |SHAP|)"),
        height=340,
    )

    long_rows: list[dict[str, Any]] = []
    for col in shap_df.columns:
        feat_label = FEATURE_SPECS.get(col, {}).get("label", col)
        vals = feature_df[col]
        shaps = shap_df[col]
        for v, s in zip(vals, shaps):
            long_rows.append(
                {
                    "feature_label": feat_label,
                    "shap_value": float(s),
                    "value_display": format_feature_value(col, v),
                    "direction": "Risk +" if s >= 0 else "Protective -",
                }
            )
    long_df = pd.DataFrame(long_rows)
    strip = (
        alt.Chart(long_df)
        .mark_circle(size=28, opacity=0.55)
        .encode(
            y=alt.Y("feature_label:N", sort=order, title=None),
            x=alt.X("shap_value:Q", title="Patient TreeSHAP Contribution (log-odds)"),
            color=alt.Color(
                "direction:N",
                scale=alt.Scale(domain=["Risk +", "Protective -"], range=[COLOR_HIGH, COLOR_LOW]),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=[
                alt.Tooltip("feature_label:N", title="Feature"),
                alt.Tooltip("value_display:N", title="Value"),
                alt.Tooltip("shap_value:Q", title="SHAP", format="+.3f"),
            ],
        )
    )
    zero_rule = alt.Chart(pd.DataFrame([{"x": 0.0}])).mark_rule(color="#64748B").encode(x="x:Q")
    dist_chart = _style_chart(
        alt.layer(strip, zero_rule).properties(title="Holdout Patient SHAP Spread (n = 184)"),
        height=340,
    )
    return imp_chart, dist_chart


# Build a grouped subgroup performance comparison chart for Sex or Age slices.
def build_subgroup_chart(subgroup_df: pd.DataFrame, group_col: str) -> alt.Chart:
    melted = subgroup_df.melt(
        id_vars=[group_col],
        value_vars=["recall", "specificity", "f1", "roc_auc"],
        var_name="metric",
        value_name="score",
    )
    metric_labels = {
        "recall": "Recall",
        "specificity": "Specificity",
        "f1": "F1",
        "roc_auc": "ROC-AUC",
    }
    melted["metric"] = melted["metric"].map(metric_labels)
    return _style_chart(
        alt.Chart(melted)
        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X(f"{group_col}:N", title=group_col),
            xOffset="metric:N",
            y=alt.Y("score:Q", title="Score", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color(
                "metric:N",
                scale=alt.Scale(
                    domain=["Recall", "Specificity", "F1", "ROC-AUC"],
                    range=[COLOR_HIGH, COLOR_LOW, COLOR_BORDERLINE, "#2563EB"],
                ),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=[
                alt.Tooltip(f"{group_col}:N", title="Subgroup"),
                alt.Tooltip("metric:N", title="Metric"),
                alt.Tooltip("score:Q", title="Score", format=".3f"),
            ],
        ),
        height=270,
    )


# Build the Cholesterol MNAR missingness vs HeartDisease prevalence bar chart.
def build_mnar_comparison_chart(df: pd.DataFrame) -> alt.Chart:
    work = df.copy()
    work["chol_status"] = np.where(
        work["Cholesterol"].isna(), "Cholesterol Missing (NaN)", "Cholesterol Observed"
    )
    summary = (
        work.groupby("chol_status", as_index=False)
        .agg(n=(TARGET_COL, "size"), pos_rate=(TARGET_COL, "mean"))
    )
    return _style_chart(
        alt.Chart(summary)
        .mark_bar(cornerRadiusEnd=4, size=34)
        .encode(
            y=alt.Y("chol_status:N", title=None),
            x=alt.X("pos_rate:Q", title="Heart Disease Rate", axis=alt.Axis(format=".0%"), scale=alt.Scale(domain=[0, 1])),
            color=alt.Color(
                "chol_status:N",
                scale=alt.Scale(
                    domain=["Cholesterol Missing (NaN)", "Cholesterol Observed"],
                    range=[COLOR_HIGH, COLOR_LOW],
                ),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("chol_status:N", title="Group"),
                alt.Tooltip("n:Q", title="Patients"),
                alt.Tooltip("pos_rate:Q", title="Disease Rate", format=".1%"),
            ],
        ),
        height=130,
    )


# Build class-separated continuous histogram + boxplot for Cohort EDA.
def build_eda_distribution_chart(df: pd.DataFrame, feature: str) -> alt.VConcatChart:
    sub = df[[feature, TARGET_COL]].dropna().copy()
    sub["Outcome"] = np.where(sub[TARGET_COL] == 1, "Heart Disease (1)", "No Disease (0)")
    label = FEATURE_SPECS.get(feature, {}).get("label", feature)

    hist = (
        alt.Chart(sub)
        .mark_bar(opacity=0.62)
        .encode(
            x=alt.X(f"{feature}:Q", bin=alt.Bin(maxbins=24), title=None),
            y=alt.Y("count():Q", stack=None, title="Patients"),
            color=alt.Color(
                "Outcome:N",
                scale=alt.Scale(
                    domain=["No Disease (0)", "Heart Disease (1)"],
                    range=[COLOR_NEGATIVE_CLASS, COLOR_POSITIVE_CLASS],
                ),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=[alt.Tooltip("Outcome:N"), alt.Tooltip("count():Q", title="Count")],
        )
        .properties(height=220)
    )
    box = (
        alt.Chart(sub)
        .mark_boxplot(extent=1.5, size=22)
        .encode(
            x=alt.X(f"{feature}:Q", title=label),
            y=alt.Y("Outcome:N", title=None),
            color=alt.Color(
                "Outcome:N",
                scale=alt.Scale(
                    domain=["No Disease (0)", "Heart Disease (1)"],
                    range=[COLOR_NEGATIVE_CLASS, COLOR_POSITIVE_CLASS],
                ),
                legend=None,
            ),
        )
        .properties(height=90)
    )
    return alt.vconcat(hist, box).configure_view(strokeOpacity=0)


# Build positive-rate and count charts for a categorical or binary feature in Cohort EDA.
def build_categorical_rate_chart(df: pd.DataFrame, feature: str) -> tuple[alt.LayerChart, alt.Chart]:
    sub = df[[feature, TARGET_COL]].dropna().copy()
    sub[feature] = sub[feature].astype(str)
    baseline = float(sub[TARGET_COL].mean()) if len(sub) else 0.0
    summary = (
        sub.groupby(feature, as_index=False)
        .agg(n=(TARGET_COL, "size"), pos_rate=(TARGET_COL, "mean"))
        .sort_values("pos_rate", ascending=False)
    )
    order = summary[feature].tolist()

    rate_bars = (
        alt.Chart(summary)
        .mark_bar(cornerRadiusEnd=3, color=COLOR_POSITIVE_CLASS, opacity=0.85)
        .encode(
            y=alt.Y(f"{feature}:N", sort=order, title=None),
            x=alt.X("pos_rate:Q", title="Heart Disease Rate", axis=alt.Axis(format=".0%"), scale=alt.Scale(domain=[0, 1])),
            tooltip=[
                alt.Tooltip(f"{feature}:N", title=feature),
                alt.Tooltip("pos_rate:Q", title="Disease Rate", format=".1%"),
                alt.Tooltip("n:Q", title="Patients"),
            ],
        )
    )
    base_rule = (
        alt.Chart(pd.DataFrame([{"x": baseline}]))
        .mark_rule(strokeDash=[5, 4], strokeWidth=2, color="#334155")
        .encode(x="x:Q")
    )
    rate_chart = _style_chart(alt.layer(rate_bars, base_rule).properties(title="Positive Rate vs. Cohort Baseline"), height=220)

    count_chart = _style_chart(
        alt.Chart(summary)
        .mark_bar(cornerRadiusEnd=3, color=COLOR_SLATE)
        .encode(
            y=alt.Y(f"{feature}:N", sort=order, title=None),
            x=alt.X("n:Q", title="Patient Count"),
            tooltip=[alt.Tooltip(f"{feature}:N", title=feature), alt.Tooltip("n:Q", title="Patients")],
        )
        .properties(title="Subgroup Sample Size (n)"),
        height=220,
    )
    return rate_chart, count_chart


# Build a 2D feature interaction chart supporting continuous-continuous scatter or categorical-continuous strip/box.
def build_bivariate_chart(df: pd.DataFrame, x_col: str, y_col: str) -> alt.Chart:
    sub = df[[x_col, y_col, TARGET_COL]].dropna().copy()
    sub["Outcome"] = np.where(sub[TARGET_COL] == 1, "Heart Disease (1)", "No Disease (0)")
    x_is_num = pd.api.types.is_numeric_dtype(sub[x_col]) and x_col != "FastingBS"
    y_is_num = pd.api.types.is_numeric_dtype(sub[y_col]) and y_col != "FastingBS"

    color_enc = alt.Color(
        "Outcome:N",
        scale=alt.Scale(
            domain=["No Disease (0)", "Heart Disease (1)"],
            range=[COLOR_NEGATIVE_CLASS, COLOR_POSITIVE_CLASS],
        ),
        legend=alt.Legend(orient="top", title=None),
    )

    if x_is_num and y_is_num:
        return _style_chart(
            alt.Chart(sub)
            .mark_circle(size=55, opacity=0.65)
            .encode(
                x=alt.X(f"{x_col}:Q", scale=alt.Scale(zero=False)),
                y=alt.Y(f"{y_col}:Q", scale=alt.Scale(zero=False)),
                color=color_enc,
                tooltip=[x_col, y_col, "Outcome"],
            ),
            height=330,
        )

    cat_col = x_col if not x_is_num else y_col
    val_col = y_col if not x_is_num else x_col
    sub[cat_col] = sub[cat_col].astype(str)
    if pd.api.types.is_numeric_dtype(sub[val_col]) and val_col != "FastingBS":
        return _style_chart(
            alt.Chart(sub)
            .mark_boxplot(extent=1.5)
            .encode(
                x=alt.X(f"{cat_col}:N"),
                xOffset="Outcome:N",
                y=alt.Y(f"{val_col}:Q", scale=alt.Scale(zero=False)),
                color=color_enc,
            ),
            height=330,
        )

    agg = sub.groupby([cat_col, val_col], as_index=False).agg(
        n=(TARGET_COL, "size"), pos_rate=(TARGET_COL, "mean")
    )
    agg[val_col] = agg[val_col].astype(str)
    return _style_chart(
        alt.Chart(agg)
        .mark_rect()
        .encode(
            x=alt.X(f"{cat_col}:N"),
            y=alt.Y(f"{val_col}:N"),
            color=alt.Color(
                "pos_rate:Q",
                title="Disease Rate",
                scale=alt.Scale(scheme="redyellowgreen", reverse=True, domain=[0, 1]),
            ),
            tooltip=[cat_col, val_col, alt.Tooltip("n:Q", title="n"), alt.Tooltip("pos_rate:Q", format=".1%")],
        ),
        height=300,
    )


# Build encoded target Pearson correlation bars and a pairwise numeric correlation heatmap.
def build_correlation_charts(df: pd.DataFrame) -> tuple[alt.LayerChart, alt.Chart]:
    numeric_cols = ["Age", "RestingBP", "Cholesterol", "MaxHR", "Oldpeak", "HR_ratio", "FastingBS", "Cholesterol_missing", TARGET_COL]
    avail_num = [c for c in numeric_cols if c in df.columns]
    cat_cols = [c for c in ["Sex", "ChestPainType", "RestingECG", "ExerciseAngina", "ST_Slope"] if c in df.columns]
    encoded = pd.get_dummies(df[avail_num + cat_cols], columns=cat_cols, dtype=float)
    corr_target = (
        encoded.corr(numeric_only=True)[TARGET_COL]
        .drop(labels=[TARGET_COL], errors="ignore")
        .dropna()
        .sort_values(key=lambda s: s.abs(), ascending=False)
        .head(15)
        .rename_axis("feature")
        .reset_index(name="pearson_r")
    )
    corr_target["direction"] = np.where(corr_target["pearson_r"] >= 0, "Positive (+)", "Negative (-)")
    order = corr_target["feature"].tolist()

    bars = (
        alt.Chart(corr_target)
        .mark_bar(cornerRadiusEnd=3)
        .encode(
            y=alt.Y("feature:N", sort=order, title=None),
            x=alt.X("pearson_r:Q", title="Pearson r with HeartDisease", scale=alt.Scale(domain=[-0.8, 0.8])),
            color=alt.Color(
                "direction:N",
                scale=alt.Scale(domain=["Positive (+)", "Negative (-)"], range=[COLOR_HIGH, COLOR_LOW]),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=[alt.Tooltip("feature:N"), alt.Tooltip("pearson_r:Q", format="+.3f")],
        )
    )
    zero = alt.Chart(pd.DataFrame([{"x": 0.0}])).mark_rule(color="#64748B").encode(x="x:Q")
    target_chart = _style_chart(alt.layer(bars, zero).properties(title="Top Encoded Correlations with HeartDisease"), height=360)

    pair_corr = df[avail_num].corr(numeric_only=True).reset_index().melt("index")
    pair_corr.columns = ["feat_x", "feat_y", "r"]
    heatmap = _style_chart(
        alt.Chart(pair_corr)
        .mark_rect()
        .encode(
            x=alt.X("feat_x:N", title=None),
            y=alt.Y("feat_y:N", title=None),
            color=alt.Color(
                "r:Q",
                title="Pearson r",
                scale=alt.Scale(scheme="blueorange", domain=[-1, 1]),
            ),
            tooltip=[
                alt.Tooltip("feat_x:N", title="X"),
                alt.Tooltip("feat_y:N", title="Y"),
                alt.Tooltip("r:Q", title="Pearson r", format="+.3f"),
            ],
        )
        .properties(title="Numeric & Engineered Feature Correlation Matrix"),
        height=360,
    )
    return target_chart, heatmap
