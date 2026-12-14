# Heart disease classification: modeling and evaluation report

## 1. Summary and production selection

We evaluated nine classification and clustering models on `data/processed/train.csv` (`n = 734`, 55.3% positive) using the predefined stratified 5-fold split in `data/processed/cv_folds.csv` ([notebooks/model_experiments.ipynb](../notebooks/model_experiments.ipynb)). All preprocessing and imputation ran inside each cross-validation fold, and `data/processed/test.csv` (`n = 184`, 55.4% positive) remained untouched until a single holdout check at the end.

`XGBoost` paired with distance-weighted `KNNImputer(n_neighbors=19, weights="distance")` and a `0.34` probability cutoff was selected for deployment ([configs/config.yaml](../configs/config.yaml)):

- **Cross-validation (`train.csv`, `n = 734`):** `0.9286` ROC-AUC, `0.9265` PR-AUC, and `0.1008` Brier score. Lowering the decision cutoff from `0.50` to `0.34` raised out-of-fold recall from `87.93%` to `92.36%` (`31` missed cases instead of `49`) while holding F1 at `0.8772`.
- **Holdout test (`test.csv`, `n = 184`, `threshold = 0.34`):** `0.9256` ROC-AUC, `0.9322` PR-AUC, `94.12%` recall (`96` of `102` heart-disease cases detected, `6` missed), `81.71%` specificity, `0.9014` F1, `88.59%` accuracy, and `0.1013` Brier score.

## 2. Preprocessing and `Cholesterol` imputation experiments

Earlier runs evaluated every algorithm twice (with and without `Cholesterol`), producing 18 leaderboard rows even though dropping `Cholesterol` changed supervised ROC-AUC by less than `0.003` (roughly one-tenth of the `~0.030` fold-to-fold standard deviation). Investigating why `Cholesterol` behaved differently across pipelines exposed two data-quality issues documented in [reports/data_report.md](data_report.md):

1. **Cohort missingness shortcut in native `NaN` splits:** In `train.csv`, `129` of `734` rows (`17.6%`) had `Cholesterol == 0` recoded to `NaN`, and `89.9%` of those missing rows had `HeartDisease == 1` due to merged hospital cohorts where serum cholesterol was never recorded. Passing raw `NaN`s to `XGBoost` let tree splits treat missingness itself as a disease signal. In [app/streamlit_app.py](../app/streamlit_app.py), that shortcut would inflate predicted risk whenever a user leaves an optional cholesterol field blank.
2. **Variance collapse under flat median imputation:** Filling all `129` missing rows with a constant training median (`~238 mg/dL`) ignored patient age, sex, blood pressure, and blood sugar, placing 18% of patients on a single hyperplane and distorting Euclidean centroids for `K-Means` and `E-Means`.

To pick a single leak-free imputer, we masked observed `Cholesterol` values across 5 folds on the `605` non-missing training rows and measured reconstruction accuracy alongside 9-model classification AUC:

| Imputer | MAE (mg/dL) | RMSE (mg/dL) | Imputed Std (mg/dL) | Corr w/ True `Cholesterol` | 9-Model Mean ROC-AUC |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **`KNNImputer (k=19, distance)`** *(after `RobustScaler` + `OneHotEncoder`)* | **43.86** | **59.52** | **17.06** | **+0.1496** | **0.9133** |
| `IterativeImputer` (`BayesianRidge`) | 44.13 | 59.68 | 3.50 | +0.0076 | 0.9133 |
| `SimpleImputer (strategy="median")` | 44.00 | 60.26 | 1.50 | -0.0337 | 0.9131 |

Because linear correlations between `Cholesterol` and the remaining clinical variables are weak, `IterativeImputer` (`BayesianRidge`) shrank its regression weights nearly to zero (`Std = 3.50 mg/dL`, `r = +0.0076`) while also depending on `sklearn.experimental`. Distance-weighted `KNNImputer(n_neighbors=19)` achieved the lowest reconstruction error, preserved patient-level spread (`Std = 17.06 mg/dL`), improved `K-Means` and `E-Means` by `+0.0035` ROC-AUC, and imputed the single missing `RestingBP` row in `test.csv` without extra branching. We standardized all nine models on one pipeline in [src/features.py](../src/features.py): `RobustScaler` on continuous features + most-frequent imputation on `FastingBS` + `OneHotEncoder(handle_unknown="ignore")` on categoricals, followed by `KNNImputer(n_neighbors=19, weights="distance")`.

## 3. Nine-model cross-validation benchmark

All nine models were evaluated out-of-fold on `train.csv` (`n = 734`) at the standard `0.50` cutoff before threshold tuning, sorted by `("roc_auc", "f1", "recall")`:

| Rank | Model | ROC-AUC | PR-AUC | F1 | Recall | Specificity | Precision | Accuracy | Brier | Log Loss | Fold AUC (Mean ± Std) |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | **XGBoost** | **0.9286** | **0.9265** | **0.8771** | 0.8793 | **0.8445** | **0.8750** | **0.8638** | **0.1008** | **0.3336** | `0.9303 ± 0.0303` |
| 2 | **Random Forest** | 0.9271 | 0.9212 | 0.8712 | 0.8916 | 0.8079 | 0.8518 | 0.8542 | 0.1039 | 0.3409 | `0.9300 ± 0.0276` |
| 3 | **MLP (1 Layer: `32`)** | 0.9226 | 0.9262 | 0.8676 | 0.8793 | 0.8171 | 0.8561 | 0.8515 | 0.1073 | 0.3482 | `0.9252 ± 0.0322` |
| 4 | **Logistic Regression** | 0.9186 | 0.9218 | 0.8627 | 0.8670 | 0.8232 | 0.8585 | 0.8474 | 0.1101 | 0.3569 | `0.9223 ± 0.0386` |
| 5 | **MLP (2 Layers: `32, 16`)** | 0.9185 | 0.9199 | 0.8645 | 0.8719 | 0.8201 | 0.8571 | 0.8488 | 0.1091 | 0.3593 | `0.9203 ± 0.0331` |
| 6 | **KNN (`k=15`, distance)** | 0.9144 | 0.9091 | 0.8665 | 0.8793 | 0.8140 | 0.8541 | 0.8501 | 0.1111 | 0.7087 | `0.9157 ± 0.0356` |
| 7 | **SVM (RBF, calibrated)** | 0.9121 | 0.9070 | 0.8715 | **0.8941** | 0.8049 | 0.8501 | 0.8542 | 0.1110 | 0.3654 | `0.9160 ± 0.0364` |
| 8 | **K-Means (`k=2`)** | 0.8889 | 0.8990 | 0.8196 | 0.7833 | 0.8415 | 0.8595 | 0.8093 | 0.1609 | 0.5023 | `0.8874 ± 0.0497` |
| 9 | **E-Means (`k=2`, 5 epochs)** | 0.8886 | 0.8993 | 0.8184 | 0.7882 | 0.8293 | 0.8511 | 0.8065 | 0.1610 | 0.5025 | `0.8874 ± 0.0502` |

### Findings across model families

1. **Tree ensembles lead on mixed clinical features:** `XGBoost` (`0.9286` ROC-AUC) and `Random Forest` (`0.9271` ROC-AUC) ranked first and second with the lowest Brier scores (`0.1008` and `0.1039`) and lowest fold variance (`±0.028` to `±0.030`). Even after removing the `Cholesterol` `NaN` shortcut via `KNNImputer`, shallow boosted trees (`max_depth=3`) captured interactions between categorical indicators (`ST_Slope`, `ChestPainType`, `FastingBS`) and continuous exercise measurements (`MaxHR`, `Oldpeak`) better than smooth or distance-based models.
2. **One hidden layer outperformed two on `n = 734`:** A single-layer `MLPClassifier(hidden_layer_sizes=(32,), alpha=1.0)` placed third overall (`0.9226` ROC-AUC, `0.9262` PR-AUC), edging out `Logistic Regression` (`0.9186` ROC-AUC) by learning smooth nonlinear combinations. Adding a second hidden layer (`(32, 16)`) required doubling L2 regularization (`alpha=2.0`) to prevent memorizing the ~587-row training folds and still finished slightly lower in ROC-AUC (`0.9185`), confirming that extra network depth adds variance without gain at this sample size.
3. **Linear, neighbor, and kernel models performed within a narrow band:** `Logistic Regression` (`0.9186`), `KNN` (`0.9144`), and `SVM (RBF)` (`0.9121`) were separated by only `0.0065` ROC-AUC. While `KNN` matched `Logistic Regression` on Brier score (`0.1111`), occasional unanimous 15-neighbor neighborhoods produced exact `0.0` or `1.0` probabilities that penalized `log_loss` (`0.7087`).
4. **Unsupervised 2-cluster baselines (`K-Means` and `E-Means`):** We adapted `sklearn.cluster.KMeans` and Meta FAIR's `NumpyEmeans` (`faiss-cpu==1.16.0`, [arXiv:2611.09501](https://arxiv.org/abs/2611.09501)) into binary classifiers in [src/train.py](../src/train.py) by aligning `k = 2` centroids to training-fold positive rates and computing probabilities from relative squared centroid distances $d_0^2 / (d_0^2 + d_1^2)$. `E-Means` matched `K-Means` within `0.0003` ROC-AUC (`0.8886` vs. `0.8889`) in 5 mini-batch exponential moving average passes. Both reached ~81% accuracy without using labels to place centroids, and both trailed supervised models by ~4 percentage points in AUC and ~9 points in recall because Euclidean clustering weights weak predictors (`RestingBP`, `Age`) equally alongside strong ones (`ST_Slope`, `ChestPainType`).

## 4. Probability threshold selection for clinical screening

Because missing a true heart-disease diagnosis (`FN`) carries higher clinical cost than flagging a borderline patient for follow-up (`FP`), we swept decision thresholds from `0.20` to `0.70` on `XGBoost`'s out-of-fold probabilities (`train.csv`, `n = 734`):

| Threshold | Criterion on OOF (`train.csv`) | Accuracy | Precision | Recall | Specificity | F1 | Missed (`FN`) | False Alarms (`FP`) |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0.50` | Default probability cutoff | 0.8638 | 0.8750 | 0.8793 | 0.8445 | 0.8771 | 49 | 51 |
| `0.44` | Maximum F1 & maximum accuracy | **0.8706** | 0.8694 | 0.9015 | 0.8323 | **0.8851** | 40 | 55 |
| **`0.34`** | **Selected clinical screening cutoff (`≥92%` recall)** | 0.8569 | 0.8352 | **0.9236** | 0.7744 | 0.8772 | **31** | 74 |

We locked `threshold = 0.34` in [configs/config.yaml](../configs/config.yaml), cutting missed training-set cases from `49` down to `31` (`+4.4` percentage points of sensitivity) while preserving the same F1 score (`0.8772` vs. `0.8771`) as the `0.50` default.

## 5. Final holdout evaluation and TreeSHAP feature drivers

Fitting the finalized `XGBoost` pipeline once on all `734` rows of `train.csv` and evaluating on the sealed `test.csv` (`n = 184`, `102` positive / `82` negative) confirmed generalization without overfitting:

| Split & Cutoff | ROC-AUC | PR-AUC | Recall | Specificity | Precision | F1 | Accuracy | Brier | Confusion (`TN / FP / FN / TP`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 5-Fold OOF (`train.csv`, `thr = 0.34`) | 0.9286 | 0.9265 | 0.9236 | 0.7744 | 0.8352 | 0.8772 | 0.8569 | 0.1008 | `254 / 74 / 31 / 375` |
| Holdout Test (`test.csv`, `thr = 0.50` ref) | 0.9256 | 0.9322 | 0.8725 | 0.8902 | 0.9082 | 0.8900 | 0.8804 | 0.1013 | `73 / 9 / 13 / 89` |
| **Holdout Test (`test.csv`, `thr = 0.34` locked)** | **0.9256** | **0.9322** | **0.9412** | **0.8171** | **0.8649** | **0.9014** | **0.8859** | **0.1013** | **`67 / 15 / 6 / 96`** |

On `test.csv`, the `0.34` cutoff reduced missed heart-disease cases by more than half compared to `0.50` (`6` false negatives vs. `13`, catching `96` of `102` positive patients) while also improving holdout F1 (`0.9014` vs. `0.8900`) and accuracy (`88.59%` vs. `88.04%`). Holdout ROC-AUC (`0.9256`) and Brier score (`0.1013`) closely matched 5-fold CV (`0.9286` and `0.1008`).

Aggregating exact TreeSHAP log-odds contributions across one-hot categories onto the 11 clinical inputs ([src/predict.py](../src/predict.py)) over `test.csv` (`n = 184`) shows which measurements drive predictions:

| Rank | Feature | Mean `|SHAP|` (log-odds) | Primary clinical role in model |
| ---: | :--- | ---: | :--- |
| 1 | `ST_Slope` | `1.3129` | Strongest predictor (`Up` strongly protective; `Flat`/`Down` elevate risk) |
| 2 | `ChestPainType` | `0.8938` | `ASY` (asymptomatic) sharply increases predicted risk vs. `ATA`/`NAP` |
| 3 | `Sex` | `0.3982` | Higher baseline cohort prevalence in male patients |
| 4 | `FastingBS` | `0.3257` | Fasting blood sugar `> 120 mg/dL` shifts log-odds upward |
| 5 | `MaxHR` | `0.3234` | Lower peak exercise heart rate increases predicted risk |
| 6 | `Oldpeak` | `0.3229` | Higher ST depression increases predicted risk |
| 7 | `ExerciseAngina` | `0.2918` | Exercise-induced angina (`Y`) reinforces ST-segment risk signals |
| 8 | `Cholesterol` | `0.2128` | Moderate nonlinear contribution after `KNNImputer` reconstruction |
| 9 | `Age` | `0.1614` | Gradual risk increase in older patients |
| 10 | `RestingBP` | `0.1449` | Modest secondary effect at elevated blood pressures |
| 11 | `RestingECG` | `0.0729` | Minor adjustment across `Normal`, `ST`, and `LVH` |

## 6. Saved artifacts and inference readiness

The production pipeline is ready for [app/streamlit_app.py](../app/streamlit_app.py):

- **Configuration:** [configs/config.yaml](../configs/config.yaml) stores feature lists, `KNNImputer` parameters (`n_neighbors: 19`, `weights: distance`), `XGBoost` hyperparameters, and `threshold: 0.34`.
- **Serialized bundle:** `models/xgboost_pipeline.joblib` (gitignored) bundles the fitted `Pipeline` with `threshold = 0.34`.
- **Inference and explainability:** [src/predict.py](../src/predict.py) provides `predict_heart_disease` (returning calibrated risk probability, binary screening decision, and active threshold after automatic `0 -> NaN` cleaning) and `explain_prediction` (returning the 11-feature TreeSHAP table for patient-level explanations in the UI).
