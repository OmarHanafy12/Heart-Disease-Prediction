# Heart Disease Risk Screener & Analytics Dashboard

**Live Demo:** [https://heart-disease-prediction-omar.streamlit.app/](https://heart-disease-prediction-omar.streamlit.app/)

An end-to-end clinical heart disease classification pipeline and 4-view **Streamlit** web application built on the 918-patient UCI Heart Disease dataset (`11` clinical predictors + binary `HeartDisease` target).

## Key Highlights

- **Production Pipeline (`XGBoost` + `KNNImputer(k=19, distance)`):** Standardizes continuous clinical features with `RobustScaler`, engineers chronotropic competence (`HR_ratio = MaxHR / (220 - Age)`) and non-negative `Oldpeak` decomposition (`Oldpeak_pos`), one-hot encodes categoricals, and imputes unrecorded `Cholesterol` / `RestingBP` values via distance-weighted `KNNImputer`—preventing merged-cohort missingness shortcuts in clinical deployment.
- **Clinical Screening Cutoff (`threshold = 0.34`):** Tuned on 5-fold out-of-fold probabilities (`train.csv`, `n = 734`) to prioritize sensitivity:
  - **Holdout Test (`test.csv`, `n = 184`, `thr = 0.34`):** `0.9256` ROC-AUC, `0.9322` PR-AUC, `94.12%` recall (`96 / 102` cases detected), `81.71%` specificity, `0.9014` F1, and `0.1013` Brier score.
- **Patient-Level & Global TreeSHAP Explainability:** Aggregates exact TreeSHAP log-odds contributions back onto the 11 clinical input features (`src/predict.py`).

## Streamlit Application (4 Views)

Live on **Streamlit Community Cloud:** [https://heart-disease-prediction-omar.streamlit.app/](https://heart-disease-prediction-omar.streamlit.app/)

1. **Patient Risk Screener (`app/views/screener.py`, `/`):** Live reactive clinical controls, clinical presets (`Low-Risk Profile`, `Borderline Screening Case`, `High-Risk Silent Ischemia`, `Unmeasured Cholesterol Case`) + holdout test row loader, `"Not measured (KNN-impute)"` toggles displaying reconstructed `Cholesterol`/`RestingBP` values, 3-tier risk bar, 11-feature diverging TreeSHAP attribution, and training-cohort percentile context.
2. **Batch CSV Scoring (`app/views/batch.py`, `/batch`):** CSV template download, schema/range validator preserving extra ID columns, one-click holdout test demo (`n = 184`), batch risk-tier histogram, automatic confusion matrix & metrics when `HeartDisease` is present, per-patient SHAP drill-down, and scored CSV export.
3. **Cohort EDA Dashboard (`app/views/eda_dashboard.py`, `/eda_dashboard`):** Defaults to the leak-free training split (`train.csv`, `n = 734`) with interactive cohort filters, `Cholesterol` MNAR missingness audit, class-separated distributions, categorical target rates, 2D feature interactions, and correlation analysis.
4. **Model & Benchmark Evaluation (`app/views/model_dashboard.py`, `/model_dashboard`):** 9-model 5-fold CV leaderboard, interactive `XGBoost` threshold explorer (`Holdout Test` vs `5-Fold OOF`) with Confusion Matrix, ROC/PR/Calibration curves, global TreeSHAP summary, and `Sex`/`Age` subgroup audit.

## Repository Structure

```text
├── .streamlit/config.toml        # Clean clinical light theme & server defaults
├── app/
│   ├── streamlit_app.py          # st.navigation entrypoint & sidebar model card
│   ├── clinical_meta.py          # Feature specs, presets, risk tiers & CSV validator
│   ├── state.py                  # Cached loaders & self-healing model fallback
│   ├── charts.py                 # Altair & Matplotlib visualization builders
│   └── views/                    # screener.py, batch.py, eda_dashboard.py, model_dashboard.py
├── configs/config.yaml           # Feature schema, imputer settings, XGBoost params & threshold
├── data/processed/               # Stratified train.csv (734), test.csv (184) & cv_folds.csv
├── models/
│   ├── xgboost_pipeline.joblib   # Production pipeline + threshold=0.34 bundle
│   └── cv_benchmark.json         # Reproducible 9-model CV leaderboard & OOF probabilities
├── notebooks/                    # EDA.ipynb & model_experiments.ipynb
├── reports/                      # data_report.md & models_report.md
├── src/                          # data.py, features.py, train.py, evaluate.py, predict.py
└── tests/                        # Unit tests & headless Streamlit AppTest suite
```

## Quickstart (Local)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional) Re-train production bundle & regenerate 9-model CV benchmark JSON
python -m src.train

# 3. Run the test suite (unit + headless Streamlit AppTest)
pytest -v

# 4. Launch the Streamlit application
streamlit run app/streamlit_app.py
```

## Cloud Deployment (Streamlit Community Cloud)

- **Live Deployment:** [https://heart-disease-prediction-omar.streamlit.app/](https://heart-disease-prediction-omar.streamlit.app/)
- **Source & Entrypoint:** `OmarHanafy12/heart_disease` (`main` branch, main file `app/streamlit_app.py`).
- **Environment & Dependencies:** Runs on Python `3.12+` using flexible `>=` bounds in `requirements.txt`.
- **Tracked Artifacts:** `data/processed/*.csv`, `models/xgboost_pipeline.joblib`, `models/cv_benchmark.json`, and `.streamlit/config.toml` are tracked in Git so deployments boot directly without manual build steps.
- **Cross-Version Resilience:** If a cloud runtime uses a different Python/pickle ABI than the serialized `.joblib` file, `app/state.py` automatically falls back to fitting the `XGBoost` pipeline in memory from `data/processed/train.csv`.
- **HuggingFace Spaces Alternative:** Use the Streamlit SDK (`app_file: app/streamlit_app.py`) or a `python:3.14-slim` Docker container running `streamlit run app/streamlit_app.py --server.port=7860 --server.address=0.0.0.0`.

> **Disclaimer:** This application is for educational and research purposes only and is not intended for clinical diagnosis or medical decision-making.
