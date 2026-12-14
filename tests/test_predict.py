import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.predict import (
    explain_prediction,
    explain_predictions_batch,
    get_imputed_clinical_values,
    load_model_bundle,
    predict_heart_disease,
)
from src.train import train_and_save_final_model
from tests.test_train import _make_toy_xy


def test_train_save_predict_and_explain_roundtrip(tmp_path: Path | None = None):
    X, y = _make_toy_xy(40)

    with tempfile.TemporaryDirectory() as fallback_dir:
        out_dir = tmp_path if tmp_path is not None else Path(fallback_dir)
        artifact = out_dir / "toy_xgb.joblib"

        saved_bundle = train_and_save_final_model(X, y, artifact_path=artifact)
        assert artifact.exists()
        assert np.isclose(saved_bundle["threshold"], 0.34)

        loaded_bundle = load_model_bundle(artifact)
        patient = {
            "Age": 58,
            "Sex": "M",
            "ChestPainType": "ASY",
            "RestingBP": 140,
            "Cholesterol": 0,  # impossible zero -> cleaned to NaN -> KNN-imputed
            "FastingBS": 1,
            "RestingECG": "ST",
            "MaxHR": 118,
            "ExerciseAngina": "Y",
            "Oldpeak": 2.2,
            "ST_Slope": "Flat",
        }
        single_res = predict_heart_disease(patient, bundle=loaded_bundle)
        assert list(single_res.columns) == ["probability", "prediction", "threshold"]
        assert len(single_res) == 1
        prob = float(single_res["probability"].iloc[0])
        assert 0.0 <= prob <= 1.0
        assert single_res["prediction"].iloc[0] == int(prob >= 0.34)

        override_res = predict_heart_disease(patient, bundle=loaded_bundle, threshold=0.99)
        assert override_res["prediction"].iloc[0] == int(prob >= 0.99)

        batch_res = predict_heart_disease(X.iloc[:5], artifact_path=artifact)
        assert len(batch_res) == 5

        shap_df = explain_prediction(patient, bundle=loaded_bundle)
        assert list(shap_df.columns) == ["feature", "value", "shap_value"]
        assert len(shap_df) == 11
        assert np.isnan(shap_df.loc[shap_df["feature"] == "Cholesterol", "value"].iloc[0])
        assert not shap_df["shap_value"].isna().any()

        import shap as shap_lib
        from src.data import clean_raw_data

        Xt_patient = loaded_bundle["pipeline"][0].transform(clean_raw_data(pd.DataFrame([patient])))
        raw_shap_sum = shap_lib.TreeExplainer(loaded_bundle["pipeline"][-1]).shap_values(Xt_patient).sum()
        assert np.isclose(shap_df["shap_value"].sum(), raw_shap_sum)


def test_batch_explain_and_imputed_values_recovery(tmp_path: Path):
    X, y = _make_toy_xy(40)
    artifact = tmp_path / "toy_batch.joblib"
    bundle = train_and_save_final_model(X, y, artifact_path=artifact)

    batch_input = X.iloc[:4].copy()
    batch_input.iloc[0, batch_input.columns.get_loc("Cholesterol")] = 0.0
    batch_input.iloc[1, batch_input.columns.get_loc("RestingBP")] = 0.0

    shap_matrix, base_val = explain_predictions_batch(batch_input, bundle=bundle)
    assert shap_matrix.shape == (4, 11)
    assert isinstance(base_val, float)
    assert not shap_matrix.isna().any().any()

    row0_single = explain_prediction(batch_input, bundle=bundle, row_idx=0).set_index("feature")
    for col in shap_matrix.columns:
        assert np.isclose(shap_matrix.iloc[0][col], row0_single.loc[col, "shap_value"])

    import shap as shap_lib
    from src.data import clean_raw_data

    Xt_batch = bundle["pipeline"][0].transform(clean_raw_data(batch_input))
    raw_sums = shap_lib.TreeExplainer(bundle["pipeline"][-1]).shap_values(Xt_batch).sum(axis=1)
    assert np.allclose(shap_matrix.sum(axis=1).to_numpy(), raw_sums)

    imputed = get_imputed_clinical_values(batch_input, bundle=bundle)
    assert list(imputed.columns) == ["Age", "RestingBP", "Cholesterol", "MaxHR", "Oldpeak", "HR_ratio"]
    assert imputed.iloc[0]["Cholesterol"] > 50.0
    assert imputed.iloc[1]["RestingBP"] > 50.0
    assert np.allclose(imputed["Age"].to_numpy(), batch_input["Age"].to_numpy())
