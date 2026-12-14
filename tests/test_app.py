"""Headless Streamlit AppTest and validation tests for the 4-view Heart Disease UI."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.clinical_meta import REQUIRED_FEATURE_COLS, classify_risk_tier, validate_batch_dataframe

APP_ENTRYPOINT = str(PROJECT_ROOT / "app/streamlit_app.py")


def test_validate_batch_dataframe_and_risk_tiers():
    valid_df = pd.DataFrame(
        [
            {
                "PatientID": "PT-1",
                "Age": 55,
                "Sex": "M",
                "ChestPainType": "ASY",
                "RestingBP": 135,
                "Cholesterol": 0,
                "FastingBS": 1,
                "RestingECG": "Normal",
                "MaxHR": 130,
                "ExerciseAngina": "Y",
                "Oldpeak": 1.5,
                "ST_Slope": "Flat",
                "HeartDisease": 1,
            }
        ]
    )
    res = validate_batch_dataframe(valid_df)
    assert res["valid"] is True
    assert res["has_target"] is True
    assert res["extra_cols"] == ["PatientID"]
    assert res["stats"]["chol_imputed"] == 1
    assert any("Cholesterol" in w for w in res["warnings"])

    missing_df = valid_df.drop(columns=["ST_Slope"])
    res_missing = validate_batch_dataframe(missing_df)
    assert res_missing["valid"] is False
    assert "ST_Slope" in res_missing["errors"][0]

    bad_cat_df = valid_df[REQUIRED_FEATURE_COLS].copy()
    bad_cat_df.loc[0, "Sex"] = "UNKNOWN"
    res_cat = validate_batch_dataframe(bad_cat_df)
    assert res_cat["valid"] is False
    assert any("Sex" in e for e in res_cat["errors"])

    assert classify_risk_tier(0.15, 0.34).short_label == "Low"
    assert classify_risk_tier(0.45, 0.34).short_label == "Borderline"
    assert classify_risk_tier(0.82, 0.34).short_label == "High"


def test_screener_page_smoke_and_interactions():
    at = AppTest.from_file(APP_ENTRYPOINT, default_timeout=30).run()
    assert not at.exception
    assert len(at.title) >= 1
    assert "Screener" in at.title[0].value

    chol_cb = next(c for c in at.checkbox if c.key == "scr_chol_missing")
    chol_cb.set_value(True).run()
    assert not at.exception

    preset_sb = next(s for s in at.selectbox if s.key == "scr_preset")
    preset_sb.select("High-Risk Silent Ischemia").run()
    assert not at.exception

    thr_radio = next(r for r in at.radio if r.key == "screener_thr_preset")
    thr_radio.set_value("0.50 — Standard Cutoff").run()
    assert not at.exception


def test_batch_page_demo_scoring():
    at = AppTest.from_file(APP_ENTRYPOINT, default_timeout=30).run()
    at.switch_page("views/batch.py").run()
    assert not at.exception

    demo_btn = next(b for b in at.button if b.key == "batch_load_demo")
    demo_btn.click().run()
    assert not at.exception
    assert any(m.label == "Patients Scored" and m.value == "184" for m in at.metric)


def test_eda_and_model_dashboard_pages():
    at = AppTest.from_file(APP_ENTRYPOINT, default_timeout=30).run()

    at.switch_page("views/eda_dashboard.py").run()
    assert not at.exception
    split_sb = next(s for s in at.selectbox if s.key == "eda_split_select")
    split_sb.select("Holdout Test Split (n = 184)").run()
    assert not at.exception

    at.switch_page("views/model_dashboard.py").run()
    assert not at.exception
    eval_split = next(r for r in at.radio if r.key == "eval_split_choice")
    eval_split.set_value("5-Fold Out-of-Fold CV (train.csv, n = 734)").run()
    assert not at.exception
