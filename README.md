# 🩸 HYPO-GUARD: 15-Minute Hypoglycemia Early Warning System

**HYPO-GUARD** is a purely software-based machine learning clinical decision support system designed to forecast **Level 1 Hypoglycemia (`< 70 mg/dL`) 15 minutes in advance** for individuals with Type 1 Diabetes. 

Unlike conventional Continuous Glucose Monitoring (CGM) alerts that trigger *after* blood glucose crosses into hypoglycemia, HYPO-GUARD analyzes glucose kinematics, insulin/carbohydrate decay windows, physical exertion, and circadian patterns to provide an actionable 15-minute preventive lead window—alongside real-time **SHAP explainability**, **manual finger-prick logging**, and **automated clinical PDF reporting**.

---

## Key Features

* **15-Minute Predictive Forecasting:** Predicts impending hypoglycemia (`t + 15 min`) using leakage-free time-series feature engineering across 5-minute intervals.
* **Dual-Workflow Architecture:**
  * **Multimodal Sensor Mode:** Integrates CGM readings, insulin pump delivery (`basal_rate`, `bolus_volume_delivered`), carbohydrate intake (`carb_input`), and wearable telemetry (`steps`, `heart_rate`, `calories`).
  * **Core Glucose / Manual Finger-Prick Mode:** Evaluates 3-point capillary glucose trajectories and circadian timing for patients without continuous CGM sensors.
* **Clinical Explainability (SHAP):** Provides local per-alert feature attribution (velocity, acceleration, active bolus Insulin-on-Board, step count, nocturnal risk) so clinicians and patients understand *why* an alert triggered.
* **LibreView / CGM CSV Batch Audit:** Parses uploaded anonymized CGM CSV files to detect historical and upcoming 15-minute risk windows.
* **Automated Physician PDF Reports:** Generates downloadable clinical summaries containing Time-in-Range (TIR 70–180 mg/dL), Time Below Range (TBR <70 mg/dL), Glycemic Variability (CV%), nocturnal vs. daytime incidence, and SHAP risk drivers.

---

## Dataset & Feature Engineering

* **Dataset:** HUPA-UCM Type 1 Diabetes Dataset (28 patient cohorts, 309,392 five-minute observations; 6.59% hypoglycemia prevalence).
* **Engineered Features (32 Clinical Signals):**
  * **Glucose Kinematics:** 5m, 15m, and 30m Rate of Change (`roc_5m`, `roc_15m`, `roc_30m`), second-derivative acceleration (`gluc_accel_15m`), rolling 30m/60m volatility, distance to `70 mg/dL`, and linear 15-minute projection.
  * **Pharmacokinetics & Exertion:** 1-hour and 3-hour rolling cumulative windows for bolus insulin (approximating Insulin-on-Board) and carbohydrate intake (Carbs-on-Board), plus 30m/60m step counts and heart rate.
  * **Circadian Encoding:** Cyclical sine/cosine hour transforms (`hour_sin`, `hour_cos`) to capture overnight nocturnal hypoglycemia vulnerability.

---

## Model Validation (Patient-Wise Holdout)

Evaluated using strict **patient-wise splitting (`GroupShuffleSplit`)**—training on 20 patients (129,600 samples) and testing on **5 completely unseen holdout patients** (178,842 samples) to prevent data leakage:

| Model Architecture | ROC-AUC | PR-AUC | Sensitivity (15m Lead) | Specificity |
| :--- | :---: | :---: | :---: | :---: |
| **XGBoost (Full Multimodal)** | **0.9922** | **0.9067** | **87.04%** | **98.66%** |
| **LightGBM (Full Multimodal)** | 0.9916 | 0.9025 | 86.44% | 98.66% |
| **LightGBM (Core Glucose / Manual Mode)** | 0.9916 | 0.8975 | **87.25%** | **98.61%** |

---

## Project Structure

```text
HYPO-GUARD/
├── data/                         # HUPA-UCM patient CSV files
├── step1_explore_data.py         # Dataset schema & hypoglycemia distribution audit
├── step2_feature_engineering.py  # 15-min target alignment & 32 physiological features
├── step3_train_models.py         # Patient-wise XGBoost/LightGBM training & SHAP analysis
├── app.py                        # Interactive Streamlit clinical web application
└── README.md                     # Project documentation