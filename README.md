# ExoplanetAI: Explainable Machine Learning for NASA Kepler Transit Classification

**ExoplanetAI** is an end-to-end, scientifically guarded machine learning project for classifying **Kepler Objects of Interest (KOIs)** from the **NASA Exoplanet Archive** into planet-like signals (`CONFIRMED` / `CANDIDATE`) versus astrophysical or instrumental `FALSE POSITIVE` detections.

The core workflow is implemented in [`ExoplanetAI_NASA_Kepler_Classification.ipynb`](ExoplanetAI_NASA_Kepler_Classification.ipynb), accompanied by pinned local dataset snapshots and the exported screening model artifact in the repository root.

---

## Table of Contents

- [1. Project Motivation & Problem Formulation](#1-project-motivation--problem-formulation)
- [2. Dataset & Feature Schema](#2-dataset--feature-schema)
  - [2.1 Data Source & Snapshot Files](#21-data-source--snapshot-files)
  - [2.2 Feature Sets: Two-Experiment Design](#22-feature-sets-two-experiment-design)
- [3. Exploratory Data Analysis (EDA)](#3-exploratory-data-analysis-eda)
  - [3.1 Class Balance & Data Quality](#31-class-balance--data-quality)
  - [3.2 Numeric Summary & Extreme Skewness](#32-numeric-summary--extreme-skewness)
  - [3.3 Class-Wise Feature Separation](#33-class-wise-feature-separation)
  - [3.4 Correlation Structure & Non-Linearity](#34-correlation-structure--non-linearity)
- [4. Scientific Safeguards & Leakage Prevention](#4-scientific-safeguards--leakage-prevention)
- [5. Prediction Model Architecture & Design Reasoning](#5-prediction-model-architecture--design-reasoning)
  - [5.1 Evaluated Model Families](#51-evaluated-model-families)
  - [5.2 Why XGBoost Was Selected](#52-why-xgboost-was-selected)
- [6. Evaluation Strategy & Threshold Reasoning](#6-evaluation-strategy--threshold-reasoning)
- [7. Empirical Benchmark Results](#7-empirical-benchmark-results)
- [8. Explainability & Astrophysical Interpretation](#8-explainability--astrophysical-interpretation)
- [9. Notebook Walkthrough](#9-notebook-walkthrough)
- [10. Repository Structure & Quickstart](#10-repository-structure--quickstart)
- [11. Limitations & Future Work](#11-limitations--future-work)

---

## 1. Project Motivation & Problem Formulation

Space-based transit surveys such as NASA's *Kepler* mission detect thousands of periodic dips in stellar brightness. However, many transit-like signals are not exoplanets—they originate from eclipsing binaries, blended background eclipsing binaries, stellar variability, or spacecraft/instrumental artifacts.

ExoplanetAI models the **NASA Exoplanet Archive's historical KOI disposition labels** as a binary classification task:

| NASA Archive `koi_disposition` | Binary `target` | Snapshot Count | Meaning in Pipeline |
| :--- | :---: | ---: | :--- |
| `CONFIRMED` | `1` | 2,748 | Confirmed exoplanet |
| `CANDIDATE` | `1` | 1,977 | Vetted planet candidate (not refuted) |
| `FALSE POSITIVE` | `0` | 4,839 | Refuted transit signal (e.g., eclipsing binary, centroid offset, artifact) |
| `NOT DISPOSITIONED` | Excluded | 0 (in current snapshot) | Unlabelled objects removed prior to modeling |

> **Scientific Caution:** The model estimates similarity to historical NASA archive disposition labels from cataloged parameters. A high predicted probability is a **triage/screening score**, not independent scientific confirmation of a planet.

---

## 2. Dataset & Feature Schema

### 2.1 Data Source & Snapshot Files

The notebook queries the **NASA Exoplanet Archive TAP API** (`cumulative` KOI table). Pinned local snapshots are included in the repository root for offline reproducibility:

| File | Rows | Columns | Purpose |
| :--- | ---: | ---: | :--- |
| [`koi_cumulative_raw.csv`](koi_cumulative_raw.csv) | 9,564 | 15 | Raw NASA Cumulative KOI snapshot matching the notebook's TAP query. |
| [`koi_sample_8000.csv`](koi_sample_8000.csv) | 8,000 | 16 | Deterministic stratified working sample (`random_state=42`; `4,048` class `0`, `3,952` class `1`) matching Section 3 of the notebook. |

### 2.2 Feature Sets: Two-Experiment Design

To separate **early transit screening** from **retrospective catalog analysis**, the project evaluates two nested feature sets:

#### Experiment A — Transit-Focused Model (5 features, deployed default)
Uses measurements directly tied to the observed light-curve transit geometry and detection significance:

| Feature | Description | Units | Role in Screening |
| :--- | :--- | :--- | :--- |
| `koi_period` | Orbital period (interval between consecutive transits) | days | Separates short-period eclipsing binaries and instrumental aliases from planetary orbits |
| `koi_impact` | Sky-projected impact parameter ($b$) | dimensionless | High $b$ ($b \gtrsim 0.9$ or $> 1$) indicates grazing eclipsing binaries or V-shaped false positives |
| `koi_duration` | Transit duration from first to fourth contact | hours | Combined with period, checks physical consistency with Keplerian orbital velocity |
| `koi_depth` | Transit depth (fractional stellar flux drop during transit) | ppm | Very deep transits often reveal stellar-sized companions rather than planets |
| `koi_model_snr` | Transit signal-to-noise ratio | dimensionless | Measures detection significance relative to photometric noise |

#### Experiment B — Broad Retrospective Model (13 features)
Adds transit epoch and **derived** planetary and host-star properties (`koi_time0bk`, `koi_prad`, `koi_teq`, `koi_insol`, `koi_steff`, `koi_slogg`, `koi_srad`, `koi_kepmag`):

| Feature | Description | Units | Why Treated as Retrospective |
| :--- | :--- | :--- | :--- |
| `koi_time0bk` | Time of first transit center ($BJD - 2454833$) | BKJD | Survey-epoch / timing metadata |
| `koi_prad` | Estimated planetary radius | Earth radii ($R_\oplus$) | Derived from `koi_depth` and `koi_srad`; large inferred radii flag eclipsing binaries |
| `koi_teq` | Equilibrium temperature | K | Derived from stellar properties and orbital separation |
| `koi_insol` | Insolation flux | Earth flux ($S_\oplus$) | Derived radiative flux incident on the body |
| `koi_steff` | Host star effective temperature | K | Stellar characterization parameter |
| `koi_slogg` | Host star surface gravity ($\log_{10} g$) | $\log_{10}(\text{cm/s}^2)$ | Distinguishes main-sequence dwarfs from giants (which skew radius inference) |
| `koi_srad` | Host star radius | Solar radii ($R_\odot$) | Needed to convert flux depth into physical companion radius |
| `koi_kepmag` | *Kepler*-band apparent magnitude | mag | Apparent brightness affecting photometric noise and blend likelihood |

---

## 3. Exploratory Data Analysis (EDA)

### 3.1 Class Balance & Data Quality

- **Total records:** `9,564` KOIs across **`8,214` unique host stars (`kepid`)**, with **`0` duplicate rows**.
- **Target balance:** `4,839` False Positives (`50.60%`) vs. `4,725` Confirmed/Candidate (`49.40%`), making binary classification nearly balanced before splitting.
- **Missingness pattern:**
  - `0` missing: `kepid`, `koi_disposition`, `koi_period`, `koi_time0bk`, `koi_duration`.
  - `1` missing: `koi_kepmag`.
  - `321` missing: `koi_insol`.
  - `363` missing (`3.80%`): `koi_impact`, `koi_depth`, `koi_prad`, `koi_teq`, `koi_model_snr`, `koi_steff`, `koi_slogg`, `koi_srad` (a co-occurring block of unmodeled transit/stellar fits).

### 3.2 Numeric Summary & Extreme Skewness

Most transit and planetary observables span **orders of magnitude** with strong positive (right) skewness, which directly informs model choice:

| Feature | Non-Null | Mean | Median | Std | Min | Max | Skewness |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `koi_period` | 9,564 | 75.671 | 9.753 | 1,334.744 | 0.242 | 129,995.8 | 96.459 |
| `koi_impact` | 9,201 | 0.735 | 0.537 | 3.349 | 0.000 | 100.806 | 23.506 |
| `koi_duration` | 9,564 | 5.622 | 3.793 | 6.472 | 0.052 | 138.540 | 5.929 |
| `koi_depth` | 9,201 | 23,791.344 | 421.100 | 82,242.685 | 0.000 | 1,541,400.0 | 5.261 |
| `koi_prad` | 9,201 | 102.892 | 2.390 | 3,077.639 | 0.080 | 200,346.0 | 52.119 |
| `koi_teq` | 9,201 | 1,085.386 | 878.000 | 856.351 | 25.000 | 14,667.0 | 3.506 |
| `koi_insol` | 9,243 | 7,745.737 | 141.600 | 159,204.665 | 0.000 | 10,947,550.0 | 49.948 |
| `koi_model_snr` | 9,201 | 259.895 | 23.000 | 795.807 | 0.000 | 9,054.7 | 5.307 |
| `koi_steff` | 9,201 | 5,706.823 | 5,767.000 | 796.858 | 2,661.000 | 15,896.0 | 0.750 |
| `koi_slogg` | 9,201 | 4.310 | 4.438 | 0.433 | 0.047 | 5.364 | -3.433 |
| `koi_srad` | 9,201 | 1.729 | 1.000 | 6.127 | 0.109 | 229.908 | 20.947 |
| `koi_kepmag` | 9,563 | 14.265 | 14.520 | 1.385 | 6.966 | 20.003 | -0.796 |

### 3.3 Class-Wise Feature Separation

Comparing class medians (`False Positive` vs. `Confirmed / Candidate`) highlights strong physical contrasts:

| Feature | False Positive Median (`0`) | Confirmed/Candidate Median (`1`) | Astrophysical Interpretation |
| :--- | ---: | ---: | :--- |
| `koi_period` (d) | `5.244` | `13.367` | Short-period signals disproportionately stem from close eclipsing binaries and orbital-period artifacts. |
| `koi_impact` | `0.675` | `0.386` | False positives exhibit much higher impact parameters (grazing, V-shaped eclipses). |
| `koi_duration` (h) | `4.057` | `3.537` | Longer durations at short periods suggest stellar-scale eclipses or evolved host stars. |
| `koi_depth` (ppm) | `575.950` | `356.800` | Deeper flux drops indicate larger eclipsing companions. |
| `koi_prad` ($R_\oplus$) | `8.970` | `2.010` | Inferred radii for false positives sit in the gas-giant / brown-dwarf / stellar regime. |
| `koi_teq` (K) | `1,152.500` | `752.000` | Shorter orbits and hotter hosts raise equilibrium temperatures among false positives. |
| `koi_insol` ($S_\oplus$) | `424.010` | `75.600` | Consistent with hotter, shorter-period false positives. |
| `koi_model_snr` | `34.250` | `19.800` | Deep eclipsing binaries generate higher raw SNR than small terrestrial/sub-Neptune transits. |

### 3.4 Correlation Structure & Non-Linearity

- **Linear Correlations with `target`:** Highest linear Pearson correlations are `koi_teq` (`-0.3050`), `koi_depth` (`-0.2760`), `koi_model_snr` (`-0.2534`), `koi_steff` (`-0.1877`), `koi_duration` (`-0.1445`), and `koi_slogg` (`+0.1404`).
- **Proof of Non-Linearity (`koi_period`):** `koi_period` has near-zero linear correlation with `target` (`+0.0080`), yet it is the **single most important predictor** in tree ensembles (`+0.1862` PR-AUC permutation importance). Because false positives cluster at both ultra-short periods and extreme outliers, linear models cannot separate the regimes without non-linear partitioning.
- **Strongest Feature-Pair Correlations:**
  - `koi_impact` & `koi_prad`: `+0.6774` (grazing fits often inflate inferred planetary radius).
  - `koi_slogg` & `koi_srad`: `-0.6393` (stellar physics: giant stars have larger radii and lower surface gravity).
  - `koi_depth` & `koi_model_snr`: `+0.5797` (deeper transits yield higher photometric SNR).
  - `koi_insol` & `koi_srad`: `+0.5309` and `koi_teq` & `koi_slogg`: `-0.5274`.

---

## 4. Scientific Safeguards & Leakage Prevention

Standard ML workflows frequently produce inflated accuracy on exoplanet catalogs due to subtle domain leakage. ExoplanetAI enforces four safeguards:

1. **Exclusion of Disposition-Derived Flags & `koi_score`:**
   - The NASA table contains `koi_score` (Robovetter confidence) and false-positive flags (`koi_fpflag_nt`, `koi_fpflag_ss`, `koi_fpflag_co`, `koi_fpflag_ec`). Including them would copy archive vetting outcomes rather than learn from physical observables. None are queried or used.
2. **Host-Star Group Splitting (`GroupShuffleSplit` on `kepid`):**
   - Multi-planet systems share the same host star (`kepid`), meaning sibling KOIs share identical stellar parameters and correlated photometric noise.
   - Using `GroupShuffleSplit(n_splits=100, test_size=0.20, random_state=42)` grouped by `kepid` yields:
     - **Train set:** `7,669` KOIs across **`6,571`** unique host stars (`3,874` class `0`, `3,795` class `1`)
     - **Test set:** `1,895` KOIs across **`1,643`** unique host stars (`965` class `0`, `930` class `1`)
     - **Host-star overlap:** **`0`** (enforced with `assert len(train_groups.intersection(test_groups)) == 0`)
3. **In-Pipeline Imputation & Scaling:**
   - Missing values are imputed using `SimpleImputer(strategy="median")` fit **strictly on the training fold** inside a scikit-learn `Pipeline`, preventing test-set statistics from leaking into preprocessing.
4. **Separation of Transit-Only vs. Derived Features:**
   - Because `koi_prad`, `koi_teq`, and `koi_insol` depend on downstream stellar modeling, the **Transit-focused model** is exported as the primary early-screening artifact, while the **Broad retrospective model** serves as an upper-bound benchmark.

---

## 5. Prediction Model Architecture & Design Reasoning

### 5.1 Evaluated Model Families

Five complementary classifiers are evaluated under identical group splits and in-fold preprocessing:

| Model Family | Pipeline Steps | Imbalance Handling | Design Reasoning |
| :--- | :--- | :--- | :--- |
| **XGBoost (`XGBClassifier`)** *(Selected Best)* | `SimpleImputer(median)` | `scale_pos_weight = neg / pos` | Sequentially fits regularized shallow trees (`max_depth=4`, `learning_rate=0.04`, `n_estimators=500`, `subsample=0.85`, `colsample_bytree=0.85`, `reg_lambda=2.0`). Captures sharp multi-feature physical interactions and is invariant to heavy-tailed feature skew. |
| **Random Forest** | `SimpleImputer(median)` | `class_weight="balanced_subsample"` | Parallel bagging of 400 trees (`min_samples_leaf=2`). Reduces variance and handles non-linear boundaries and extreme outliers without feature scaling. |
| **Extra Trees** | `SimpleImputer(median)` | `class_weight="balanced"` | Bagging of 400 trees with randomized split thresholds (`min_samples_leaf=2`). Encourages smoother decision surfaces and higher recall (`0.8634` transit-only) at a modest precision trade-off. |
| **RBF SVM (`SVC`)** | `SimpleImputer(median)` $\rightarrow$ `StandardScaler()` | `class_weight="balanced"` | Radial basis function kernel (`C=2.0`, `probability=True`). Tests smooth non-linear boundaries in standardized Euclidean space; degraded when unlogged extreme outliers compress typical values. |
| **Logistic Regression** | `SimpleImputer(median)` $\rightarrow$ `StandardScaler()` | `class_weight="balanced"` | Linear baseline (`max_iter=3000`). Quantifies how much signal is linearly separable versus requiring non-linear interactions. |

### 5.2 Why XGBoost Was Selected

1. **Top Discrimination Across Both Experiments:** Achieves the highest `PR-AUC`, `ROC-AUC`, `F1`, and `Accuracy` in both the Transit-focused (`PR-AUC = 0.8998`) and Broad retrospective (`PR-AUC = 0.9167`) benchmarks.
2. **Invariance to Multi-Scale Skewness:** As shown in [Section 3.2](#32-numeric-summary--extreme-skewness), features like `koi_period` (skew `96.46`) and `koi_depth` (skew `5.26`) span orders of magnitude. Tree splits partition quantiles invariant to monotonic transformations, whereas `StandardScaler`-based Logistic Regression (`PR-AUC = 0.6231`) and RBF SVM (`PR-AUC = 0.6880`) struggle on raw transit observables.
3. **Controlled Regularization:** Shallow depth (`max_depth=4`), L2 leaf penalty (`reg_lambda=2.0`), and 85% row/column subsampling prevent overfitting to rare outliers while modeling interactions such as `koi_period` $\times$ `koi_duration` $\times$ `koi_depth`.
4. **Early-Screening Portability:** Exporting the 5-feature Transit-focused XGBoost pipeline ([`exoplanet_koi_model.joblib`](exoplanet_koi_model.joblib)) enables triage directly from light-curve transit fits without requiring downstream stellar characterization.

---

## 6. Evaluation Strategy & Threshold Reasoning

- **Why PR-AUC Is Prioritized:** Precision-Recall AUC directly evaluates positive-class (`Confirmed/candidate`) ranking quality across all probability thresholds, aligning with telescope follow-up workflows where observation time is scarce and false alarms are costly.
- **Decision Threshold Trade-Offs (Transit-Focused XGBoost):**

| Threshold | Precision | Recall | F1 Score | Screening Regime |
| :---: | :---: | :---: | :---: | :--- |
| `0.20` | 0.6837 | **0.9667** | 0.8009 | High-completeness discovery filter (misses < 3.5% of candidates) |
| `0.30` | 0.7180 | 0.9419 | 0.8149 | Broad candidate triage |
| `0.40` | 0.7550 | 0.8978 | 0.8202 | Recall-leaning screening |
| **`0.50` (Default)** | **0.8131** | **0.8419** | **0.8273** | Balanced classification (`F1`-optimal on transit-only) |
| `0.60` | 0.8512 | 0.7871 | 0.8179 | Precision-leaning follow-up prioritization |
| `0.70` | **0.8693** | 0.7151 | 0.7847 | High-purity follow-up list |

> Tune operational thresholds on a group-aware validation split according to mission cost ratios—never on the final held-out test set.

---

## 7. Empirical Benchmark Results

Evaluated on the `1,895`-KOI held-out test set (`1,643` unseen host stars, `0` overlap):

### Experiment A: Transit-Focused (5 Features)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost** | **0.8274** | 0.8131 | 0.8419 | **0.8273** | **0.9074** | **0.8998** |
| Random Forest | 0.8259 | **0.8138** | 0.8366 | 0.8250 | 0.9073 | 0.8973 |
| Extra Trees | 0.8148 | 0.7819 | 0.8634 | 0.8206 | 0.9003 | 0.8820 |
| RBF SVM | 0.7071 | 0.6413 | **0.9151** | 0.7541 | 0.7402 | 0.6880 |
| Logistic Regression | 0.6887 | 0.6263 | 0.9065 | 0.7408 | 0.7060 | 0.6231 |

**Confusion Matrix — Transit-Focused XGBoost (`threshold = 0.50`):**

| Actual \ Predicted | False Positive (`0`) | Confirmed / Candidate (`1`) |
| :--- | :---: | :---: |
| **False Positive (`0`)** | `785` (TN) | `180` (FP) |
| **Confirmed / Candidate (`1`)** | `147` (FN) | `783` (TP) |

### Experiment B: Broad Retrospective (13 Features)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost** | **0.8322** | **0.8201** | 0.8430 | **0.8314** | **0.9195** | **0.9167** |
| Random Forest | 0.8301 | 0.8187 | 0.8398 | 0.8291 | 0.9185 | 0.9151 |
| Extra Trees | 0.8296 | 0.8145 | 0.8452 | 0.8296 | 0.9153 | 0.9120 |
| RBF SVM | 0.7942 | 0.7500 | **0.8710** | 0.8060 | 0.8736 | 0.8463 |
| Logistic Regression | 0.7620 | 0.7114 | 0.8667 | 0.7814 | 0.8262 | 0.7541 |

Adding 8 derived planetary and stellar features improves XGBoost `PR-AUC` by `+0.0169` (`0.8998` $\rightarrow$ `0.9167`), confirming that the 5 pure transit observables capture nearly all of the classification signal without relying on derived stellar models.

---

## 8. Explainability & Astrophysical Interpretation

Global importance is measured via **Permutation Importance** (`n_repeats=10`, `scoring="average_precision"`), paired with **SHAP `TreeExplainer`** in Section 13 of the notebook for local per-KOI explanations.

### Transit-Focused XGBoost Permutation Importance

| Rank | Feature | Mean PR-AUC Drop | Std | Astrophysical Interpretation |
| :---: | :--- | :---: | :---: | :--- |
| 1 | `koi_period` | `0.1862` | `0.0087` | Separates short-period eclipsing binaries / aliasing artifacts and single-transit outliers from planetary orbital regimes. |
| 2 | `koi_depth` | `0.1240` | `0.0084` | Flux drop scales with $(R_p / R_\star)^2$; excessive depths point to stellar companions rather than planets. |
| 3 | `koi_impact` | `0.1098` | `0.0074` | Detects grazing eclipse geometries ($b \gtrsim 0.9$), characteristic of V-shaped eclipsing binaries. |
| 4 | `koi_model_snr` | `0.1092` | `0.0121` | Distinguishes noisy systematics from clean detections and interacts with transit depth. |
| 5 | `koi_duration` | `0.0565` | `0.0050` | Constrains transit chord duration relative to orbital period. |

In the **Broad retrospective** experiment, the top predictors are `koi_period` (`0.0777`), `koi_model_snr` (`0.0646`), `koi_prad` (`0.0566`), `koi_duration` (`0.0510`), `koi_depth` (`0.0257`), `koi_srad` (`0.0218`), and `koi_impact` (`0.0217`).

---

## 9. Notebook Walkthrough

[`ExoplanetAI_NASA_Kepler_Classification.ipynb`](ExoplanetAI_NASA_Kepler_Classification.ipynb) is organized into 16 sections:

1. **Download the NASA dataset** — Queries the live NASA TAP API (or loads uploaded CSV).
2. **Inspect the labels and prepare the target** — Filters valid dispositions and maps `target`.
3. **Optional 5,000–10,000 record working sample** — Stratified sampling toggle (`SAMPLE_SIZE = 8000`).
4. **Data quality checks** — Duplicates, missingness, data types, and numeric summary.
5. **Exploratory data analysis** — Class balance, correlation heatmap, and target-stratified histograms.
6. **Select features** — Defines `TRANSIT_FEATURES` (5) and `BROAD_FEATURES` (13).
7. **Group-aware train/test split** — `GroupShuffleSplit` on `kepid` with zero overlap assertion.
8. **Train and compare baseline models** — Logistic Regression, Random Forest, Extra Trees, RBF SVM.
9. **Optional: XGBoost** — Gradient-boosted classifier with `scale_pos_weight`.
10. **Evaluate the selected model in detail** — Classification report, confusion matrix, ROC-AUC, PR-AUC.
11. **Threshold analysis** — Precision-recall curve across probability thresholds.
12. **Feature importance** — Model-agnostic permutation importance (`average_precision`).
13. **Optional: SHAP explainability** — `TreeExplainer` summary plot on imputed test samples.
14. **Predict on a new observation** — `predict_observation()` inference helper.
15. **Save the trained model and feature schema** — Exports `.joblib` and metadata `.json`.
16. **Conclusions and report checklist** — Scientific reporting checklist and cautions.

---

## 10. Repository Structure & Quickstart

```text
APALAB/
├── ExoplanetAI_NASA_Kepler_Classification.ipynb   # Main interactive Colab / Jupyter notebook
├── README.md                                      # Project documentation, EDA, and model reasoning
├── requirements.txt                               # Core Python dependencies
├── .gitignore
├── koi_cumulative_raw.csv                         # Raw NASA Cumulative KOI snapshot (9,564 rows)
├── koi_sample_8000.csv                            # Stratified 8,000-row sample (random_state=42)
├── exoplanet_koi_model.joblib                     # Exported Transit-focused XGBoost pipeline
└── exoplanet_koi_model_metadata.json              # Feature schema & export metadata
```

### Running the Notebook
- **Google Colab:** Open [`ExoplanetAI_NASA_Kepler_Classification.ipynb`](ExoplanetAI_NASA_Kepler_Classification.ipynb) in Colab and run cells sequentially (use `koi_cumulative_raw.csv` or `koi_sample_8000.csv` if offline).
- **Local Jupyter:**
  ```bash
  pip install -r requirements.txt
  # Optional for Section 13 SHAP plots:
  pip install shap
  jupyter notebook ExoplanetAI_NASA_Kepler_Classification.ipynb
  ```

### Sample Prediction & Output

Load [`exoplanet_koi_model.joblib`](exoplanet_koi_model.joblib) directly in Python to score a new transit observation:

```python
import joblib
import pandas as pd

artifact = joblib.load("exoplanet_koi_model.joblib")
pipeline = artifact["model"]

observation = pd.DataFrame([{
    "koi_period": 12.4,
    "koi_impact": 0.25,
    "koi_duration": 3.8,
    "koi_depth": 420.0,
    "koi_model_snr": 22.5,
}])

threshold = 0.5
prob = float(pipeline.predict_proba(observation)[0, 1])
pred_class = int(prob >= threshold)

result = {
    "model_name": artifact["model_name"],
    "predicted_class": pred_class,
    "predicted_label": (
        "Confirmed/candidate-like" if pred_class == 1 else "False-positive-like"
    ),
    "planet_like_probability": round(prob, 4),
    "threshold": threshold,
    "note": "Model estimate of archive-label similarity; not scientific confirmation.",
}
print(result)
```

**Output:**

```json
{
  "model_name": "XGBoost",
  "predicted_class": 1,
  "predicted_label": "Confirmed/candidate-like",
  "planet_like_probability": 0.8613,
  "threshold": 0.5,
  "note": "Model estimate of archive-label similarity; not scientific confirmation."
}
```

*(For the notebook's built-in placeholder example in Section 14 — `koi_period=10.0`, `koi_impact=0.3`, `koi_duration=3.5`, `koi_depth=500.0`, `koi_model_snr=15.0` — the exported model outputs `planet_like_probability: 0.8809`.)*

---

## 11. Limitations & Future Work

- **Archive Label Proxy:** Combining `CANDIDATE` with `CONFIRMED` treats unrefuted candidates as positive labels; some candidates may later become false positives upon follow-up.
- **No Raw Light-Curve or Pixel Diagnostics:** Tabular KOI parameters omit raw flux time series, odd-even transit depth differences, and pixel centroid offsets.
- **Mission Domain Specificity:** Models calibrated on *Kepler* (`koi_*`) photometry do not transfer directly to *TESS* or *K2* without domain adaptation.
- **Future Extensions:** `StratifiedGroupKFold` cross-validation for validation-set threshold calibration, multi-class classification (`CONFIRMED` vs. `CANDIDATE` vs. `FALSE POSITIVE`), and log-space feature transforms to test linear/kernel sensitivity to heavy-tailed distributions.
