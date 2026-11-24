# Heart Disease Dataset — Exploratory Data Report

## 1. Executive Summary

This report summarizes the data audit, cleaning decisions, split strategy, and exploratory findings for the Heart Disease binary classification dataset ([data/raw/heart.csv](../data/raw/heart.csv)). All distributional statistics, group target rates, and correlations below are computed **strictly on the training split** (`n = 734`, 80%) so the holdout test split (`n = 184`, 20%) remains untouched prior to final model evaluation.

**Key takeaways:**
- **Clean base schema, mild class imbalance:** 918 rows × 12 columns (11 clinical features + binary target `HeartDisease`), 0 explicit nulls, 0 exact duplicates, and a 55.3% / 44.7% positive-to-negative target split.
- **Two physiologically impossible zero encodings:** `Cholesterol == 0` (172 rows, 18.74%) and `RestingBP == 0` (1 row, 0.11%) represent encoded missing values and have been replaced with `NaN`.
- **Strong informative missingness (MNAR):** Rows with missing `Cholesterol` have an **89.9%** heart-disease rate in the training set (vs. **47.9%** when observed), reflecting merged hospital-cohort artifacts. Preserving vs. excluding a missingness indicator should be tested explicitly during CV and considered carefully for real-world deployment.
- **Dominant clinical predictors:** `ST_Slope`, `ChestPainType`, `ExerciseAngina`, `MaxHR`, and `Oldpeak` show the strongest separation between heart-disease and non-disease patients. Observed `Cholesterol` and `RestingBP` have weak univariate linear correlations (`|r| ≈ 0.08–0.10`).
- **Ready for modeling:** Leak-free cleaned splits (`train.csv`, `test.csv`) and reproducible 5-fold CV assignments (`cv_folds.csv`) are exported to `data/processed/`.

---

## 2. Dataset Overview & Schema

- **Raw file:** `data/raw/heart.csv` (918 rows × 12 columns)
- **Explicit missing values (raw):** 0
- **Exact duplicate rows:** 0
- **Target (`HeartDisease`):** `1` = Heart Disease (508 rows, 55.34%), `0` = No Heart Disease (410 rows, 44.66%)
- **Pandas 3.x dtype note:** Categorical text columns load as `str` (`StringDtype`), not `object`. Preprocessing pipelines should reference explicit feature lists rather than `select_dtypes(include="object")`.

| Feature | Raw Dtype | Type / Role | Raw Values / Range | Clinical Meaning |
| :--- | :--- | :--- | :--- | :--- |
| `Age` | `int64` | Continuous | 28 – 77 | Patient age in years |
| `Sex` | `str` | Binary categorical | `M`, `F` | Biological sex |
| `ChestPainType` | `str` | Nominal (4 levels) | `ASY`, `NAP`, `ATA`, `TA` | Asymptomatic, Non-Anginal, Atypical Angina, Typical Angina |
| `RestingBP` | `int64` | Continuous | 0 – 200 (92 – 200 valid) | Resting blood pressure (mm Hg) |
| `Cholesterol` | `int64` | Continuous | 0 – 603 (85 – 603 valid) | Serum cholesterol (mg/dL) |
| `FastingBS` | `int64` | Binary indicator | `0`, `1` | Fasting blood sugar > 120 mg/dL (`1` = True) |
| `RestingECG` | `str` | Nominal (3 levels) | `Normal`, `LVH`, `ST` | Resting electrocardiogram results |
| `MaxHR` | `int64` | Continuous | 60 – 202 | Maximum heart rate achieved |
| `ExerciseAngina` | `str` | Binary categorical | `N`, `Y` | Exercise-induced angina |
| `Oldpeak` | `float64` | Continuous | -2.6 – 6.2 | ST depression induced by exercise relative to rest |
| `ST_Slope` | `str` | Categorical (3 levels) | `Flat`, `Up`, `Down` | Slope of peak exercise ST segment |
| `HeartDisease` | `int64` | Binary target | `0`, `1` | Heart disease diagnosis (`1` = positive) |

---

## 3. Data Quality Audit & Cleaning Decisions

All pre-split cleaning is strictly **row-wise and stateless** (zero data leakage):

### 3.1 Impossible Zero Values
1. **`Cholesterol == 0` (172 rows, 18.74% raw):**
   - Physiologically impossible; replaced with `NaN`.
   - **Strong MNAR signal:** Overall, 152/172 (88.4%) of zero-cholesterol rows have `HeartDisease == 1`, compared to 47.7% of rows with positive cholesterol. In the training split, the positive rate is **89.9%** (116/129) for missing `Cholesterol` vs. **47.9%** (290/605) when observed.
   - **Modeling & deployment caveat:** This pattern largely stems from merging multiple UCI hospital cohorts (notably cohorts with high disease prevalence where cholesterol was unrecorded). Retaining a missingness indicator boosts benchmark CV score, but in an interactive app (`app/streamlit_app.py`), leaving cholesterol blank would sharply increase predicted risk. Evaluate models **with and without** a missingness indicator.
2. **`RestingBP == 0` (1 row, 0.11% raw):**
   - Physiologically impossible (`Age=55, Sex=M, ChestPainType=NAP, Cholesterol=0, Oldpeak=1.5, ST_Slope=Flat, HeartDisease=1`); replaced with `NaN`.
   - **Pipeline heads-up:** This single `NaN` fell into `test.csv` (`train.csv` has 0 `RestingBP` NaNs). Ensure numeric imputers in `sklearn` pipelines cover **all** numeric columns, not only `Cholesterol`.

### 3.2 Negative `Oldpeak` Values
- **Count:** 13 rows overall (**12 in train**, values from `-2.6` to `-0.1`).
- **Distribution in train:** 9 of 12 (75.0%) have `HeartDisease == 1`; spread across `ST_Slope` (`Flat`: 5, `Up`: 5, `Down`: 2).
- **Decision:** Kept raw in the cleaned splits. Test raw `Oldpeak` vs. clipping negative values at `0` (and/or an `Oldpeak > 0` flag) during 5-fold CV.

### 3.3 Extreme Values (Outliers)
- High `Cholesterol` (up to 603 mg/dL), high `RestingBP` (up to 200 mm Hg), high `Oldpeak` (up to 5.6 in train / 6.2 overall), and low `MaxHR` (down to 60 bpm) represent **real high-risk clinical cases**, not recording errors.
- **Decision:** Retained without row removal. Handle skewness and tails inside model-specific pipelines (e.g., `RobustScaler` or `PowerTransformer(method="yeo-johnson")` for linear/SVM/KNN models; raw values for tree ensembles).

---

## 4. Data Splits & Cross-Validation Setup

Exported from [notebooks/EDA.ipynb](../notebooks/EDA.ipynb) into `data/processed/` (gitignored):

| File | Shape | Share | Positive Rate | Missing Values |
| :--- | :--- | :--- | :--- | :--- |
| `data/processed/train.csv` | `(734, 12)` | 80.0% | 55.3% (`406` pos / `328` neg) | `Cholesterol`: 129, `RestingBP`: 0 |
| `data/processed/test.csv` | `(184, 12)` | 20.0% | 55.4% (`102` pos / `82` neg) | `Cholesterol`: 43, `RestingBP`: 1 |
| `data/processed/cv_folds.csv` | `(734, 2)` | — | 55.1% – 55.8% per fold | 0 |

- **Splitting method:** Stratified 80/20 `train_test_split` on `HeartDisease` (`random_state=42`), followed by **Stratified 5-Fold CV** (`shuffle=True, random_state=42`) on `train.csv` (validation fold sizes: 147, 147, 147, 147, 146).
- **No pre-encoding or pre-imputation:** Exported CSVs preserve raw categories and `NaN`s so all imputation, encoding, scaling, and feature engineering occur strictly inside CV folds.

---

## 5. Exploratory Findings (Train Set, `n = 734`)

### 5.1 Numeric Feature Distributions

| Feature | Non-Null | Missing | Mean | Std | Min | 25% | Median | 75% | Max | Skew | IQR Outliers |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Age` | 734 | 0 | 53.85 | 9.44 | 29.0 | 47.0 | 55.0 | 61.0 | 77.0 | -0.21 | 0 |
| `RestingBP` | 734 | 0 | 132.87 | 18.08 | 92.0 | 120.0 | 130.0 | 141.0 | 200.0 | 0.63 | 20 |
| `Cholesterol` | 605 | 129 | 246.56 | 59.66 | 85.0 | 210.0 | 238.0 | 277.0 | 603.0 | 1.24 | 20 |
| `MaxHR` | 734 | 0 | 136.38 | 25.83 | 60.0 | 119.0 | 138.0 | 156.0 | 202.0 | -0.19 | 2 |
| `Oldpeak` | 734 | 0 | 0.87 | 1.06 | -2.6 | 0.0 | 0.5 | 1.5 | 5.6 | 0.95 | 13 |

**Class-wise separation (`HeartDisease = 0` vs. `1`):**

| Feature | No Disease Mean (Median) | Heart Disease Mean (Median) | Direction of Risk |
| :--- | ---: | ---: | :--- |
| `Age` | 51.28 (52.0) | 55.92 (57.0) | Higher age → higher risk |
| `RestingBP` | 130.82 (130.0) | 134.53 (132.0) | Weak positive shift |
| `Cholesterol` (observed) | 241.91 (234.0) | 251.61 (247.0) | Weak positive shift (when non-missing) |
| `MaxHR` | 148.07 (150.0) | 126.93 (125.0) | Lower max HR → markedly higher risk |
| `Oldpeak` | 0.42 (0.0) | 1.22 (1.2) | Higher ST depression → markedly higher risk |

### 5.2 Categorical & Binary Feature Target Rates

Train baseline positive rate: **55.3%**.

| Feature | Category | Count | % of Train | `HeartDisease` Rate | Signal Strength |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **`ST_Slope`** | `Flat` | 374 | 51.0% | **83.2%** | Very strong |
| | `Down` | 47 | 6.4% | **83.0%** | Very strong |
| | `Up` | 313 | 42.6% | **17.9%** | Very strong (protective) |
| **`ExerciseAngina`** | `Y` | 300 | 40.9% | **84.7%** | Very strong |
| | `N` | 434 | 59.1% | **35.0%** | Very strong |
| **`ChestPainType`** | `ASY` | 403 | 54.9% | **78.7%** | Very strong |
| | `TA` | 40 | 5.4% | 45.0% | Moderate (small `n`) |
| | `NAP` | 155 | 21.1% | 33.5% | Moderate |
| | `ATA` | 136 | 18.5% | **14.0%** | Very strong (protective) |
| **`Cholesterol_missing`** *(derived)* | `1` (missing) | 129 | 17.6% | **89.9%** | Very strong (MNAR artifact) |
| | `0` (observed) | 605 | 82.4% | 47.9% | — |
| **`FastingBS`** | `1` (>120) | 168 | 22.9% | **79.2%** | Strong |
| | `0` (≤120) | 566 | 77.1% | 48.2% | — |
| **`Sex`** | `M` | 579 | 78.9% | **62.5%** | Moderate-strong (cohort is 79% male) |
| | `F` | 155 | 21.1% | **28.4%** | Moderate-strong |
| **`RestingECG`** | `ST` | 141 | 19.2% | 66.0% | Weak-moderate |
| | `LVH` | 146 | 19.9% | 57.5% | Weak |
| | `Normal` | 447 | 60.9% | 51.2% | Weak |

### 5.3 Correlation Analysis

**Top correlations with `HeartDisease` (Pearson on one-hot encoded train set; Spearman for numeric features):**

| Feature | Pearson `r` | Spearman `ρ` | Interpretation |
| :--- | ---: | ---: | :--- |
| `ST_Slope_Up` | **-0.649** | — | Strongest single negative correlate |
| `ST_Slope_Flat` | **+0.571** | — | Strongest single positive correlate |
| `ChestPainType_ASY` | **+0.518** | — | Asymptomatic chest pain strongly tracks disease |
| `ExerciseAngina_Y` | **+0.491** | — | Exercise-induced angina strongly tracks disease |
| `MaxHR` | **-0.407** | -0.411 | Lower peak heart rate tracks disease |
| `ChestPainType_ATA` | **-0.397** | — | Atypical angina strongly tracks negative class |
| `Oldpeak` | **+0.377** | +0.392 | Higher ST depression tracks disease |
| `Cholesterol_missing` | **+0.321** | +0.321 | Missing cholesterol MNAR signal |
| `Sex_M` | +0.280 | — | Higher disease prevalence in males in this cohort |
| `FastingBS` | +0.261 | +0.261 | Elevated fasting blood sugar tracks disease |
| `Age` | +0.245 | +0.255 | Older age tracks disease |
| `RestingBP` | +0.102 | +0.107 | Weak linear/monotonic signal alone |
| `Cholesterol` (observed) | +0.081 | +0.101 | Weak linear/monotonic signal alone |

**Notable feature-to-feature relationships (excluding same-category dummy pairs):**
- `ExerciseAngina_Y` ↔ `ST_Slope_Up` (`r = -0.476`) and `ST_Slope_Flat` (`r = +0.400`)
- `Oldpeak` ↔ `ST_Slope_Up` (`r = -0.459`) and `ExerciseAngina_Y` (`r = +0.414`)
- `ExerciseAngina_Y` ↔ `ChestPainType_ASY` (`r = +0.419`)
- `MaxHR` ↔ `ST_Slope_Up` (`r = +0.400`), `Age` (`r = -0.398`), and `ExerciseAngina_Y` (`r = -0.362`)
- `FastingBS` ↔ `Cholesterol_missing` (`r = +0.353`) — further evidence of cohort-level recording differences

---

## 6. Modeling Recommendations

1. **Validation & Metrics:**
   - Evaluate all candidate models using the saved **Stratified 5-Fold CV** (`cv_folds.csv`) on `train.csv`; keep `test.csv` sealed until final model selection.
   - Track **ROC-AUC** (primary), **Recall / Sensitivity** (false negatives are clinically costly), **PR-AUC / F1**, and **Brier score** (probability calibration for downstream risk scoring). Tune the decision threshold on out-of-fold probabilities.
2. **Model-Specific Pipelines (`ColumnTransformer` + `Pipeline`):**
   - **Gradient boosting (`XGBoost`, `LightGBM`, `HistGradientBoosting`):** Leave `Cholesterol` and `RestingBP` as `NaN` (native missing-value splits) and skip scaling.
   - **Linear / Kernel / Distance / RF (`LogisticRegression`, `SVM`, `KNN`, `RandomForest`):** Apply `SimpleImputer(strategy="median")` across **all** numeric features; for non-tree models, compare `RobustScaler` and `PowerTransformer(method="yeo-johnson")` on the 5 continuous features only (`Age`, `RestingBP`, `Cholesterol`, `MaxHR`, `Oldpeak`).
   - Use `OneHotEncoder(handle_unknown="ignore")` (with `drop="first"` or L2 regularization for linear models to handle dummy collinearity like `ST_Slope_Flat` vs. `ST_Slope_Up`).
3. **Priority CV Ablations:**
   - **With vs. without `Cholesterol_missing`** (quantifies cohort-artifact reliance vs. clinical generalizability).
   - **`Oldpeak < 0` raw vs. clipped at `0`** (plus optional `Oldpeak > 0` binary flag).
   - **Domain feature check:** `MaxHR / (220 - Age)` (chronotropic competence ratio).
   - **Subgroup audit:** Check recall and calibration separately by `Sex` (`M`: 78.9% vs. `F`: 21.1%) before finalizing a model.
