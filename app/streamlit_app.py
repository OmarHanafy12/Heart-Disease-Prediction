"""Streamlit entrypoint configuring st.navigation across the 4-view Heart Disease suite."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.state import get_model_bundle


def main() -> None:
    st.set_page_config(
        page_title="Heart Disease Risk Screener & Analytics",
        page_icon=":material/cardiology:",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    pages = {
        "Clinical Screening": [
            st.Page(
                "views/screener.py",
                title="Patient Risk Screener",
                icon=":material/vital_signs:",
                default=True,
            ),
            st.Page(
                "views/batch.py",
                title="Batch CSV Scoring",
                icon=":material/upload_file:",
            ),
        ],
        "Analytics & Validation": [
            st.Page(
                "views/eda_dashboard.py",
                title="Cohort EDA Dashboard",
                icon=":material/analytics:",
            ),
            st.Page(
                "views/model_dashboard.py",
                title="Model & Benchmark Evaluation",
                icon=":material/leaderboard:",
            ),
        ],
    }

    nav = st.navigation(pages)

    bundle = get_model_bundle()
    with st.sidebar:
        with st.container(border=True):
            st.markdown("**Production Model Card**")
            st.caption(
                f"Pipeline: `{bundle.get('model_name', 'XGBoost')}` + `KNNImputer(k=19)`  \n"
                f"Default Cutoff: `{float(bundle['threshold']):.2f}` (Screening)  \n"
                "Holdout ROC-AUC: `0.9256` | Recall: `94.1%`"
            )
            if bundle.get("source") == "fitted_fallback":
                st.caption("Runtime note: Fitted in-memory from `train.csv` fallback.")
        st.caption(
            "**Educational & Research Use Only:** Risk probabilities are derived from a retrospective "
            "918-patient UCI clinical cohort and are not a substitute for clinical judgment or medical diagnosis."
        )

    nav.run()


if __name__ == "__main__":
    main()
