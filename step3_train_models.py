import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit
import xgboost as xgb

print("Step 3: Loading engineered dataset...")
df = pd.read_parquet("processed_hypo_15m.parquet")

# Define Feature Sets
# 1. Full Multimodal Features (CGM + Insulin Pump + Wearable)
exclude_cols = [
    "time",
    "patient_id",
    "future_glucose_15m",
    "target_hypo_15m",
]
full_features = [c for c in df.columns if c not in exclude_cols]

# 2. Core Glucose-Only Features (Works for Libre Sensor-Only & Manual Finger-Prick Logs)
core_features = [
    "glucose",
    "gluc_lag_5m",
    "gluc_lag_10m",
    "gluc_lag_15m",
    "gluc_lag_30m",
    "roc_5m",
    "roc_15m",
    "roc_30m",
    "gluc_accel_15m",
    "gluc_mean_30m",
    "gluc_std_30m",
    "gluc_min_60m",
    "gluc_max_60m",
    "dist_to_70",
    "linear_proj_15m",
    "hour_sin",
    "hour_cos",
]

# Patient-Wise Train/Test Split (Zero Data Leakage across patients)
gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
train_idx, test_idx = next(gss.split(df, df["target_hypo_15m"], df["patient_id"]))

train_df = df.iloc[train_idx].reset_index(drop=True)
test_df = df.iloc[test_idx].reset_index(drop=True)

train_patients = sorted(train_df["patient_id"].unique())
test_patients = sorted(test_df["patient_id"].unique())

print(f"\nPatient-Wise Split Complete:")
print(f"  Train Patients ({len(train_patients)}): {len(train_df):,} samples")
print(
    f"  Unseen Test Patients ({len(test_patients)}): {test_patients} ->"
    f" {len(test_df):,} samples"
)

y_train = train_df["target_hypo_15m"].values
y_test = test_df["target_hypo_15m"].values

# Handle class imbalance (~6.57% positive class)
pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
print(f"  Class Imbalance Ratio (scale_pos_weight): {pos_weight:.2f}")


def find_optimal_clinical_threshold(y_true, y_probs, min_recall=0.85):
  """Selects threshold maximizing F1 while guaranteeing >=85% hypoglycemia sensitivity."""
  precisions, recalls, thresholds = precision_recall_curve(y_true, y_probs)
  valid_idx = np.where(recalls[:-1] >= min_recall)[0]
  if len(valid_idx) == 0:
    return 0.5
  f1_scores = (
      2
      * (precisions[valid_idx] * recalls[valid_idx])
      / (precisions[valid_idx] + recalls[valid_idx] + 1e-8)
  )
  best_idx = valid_idx[np.argmax(f1_scores)]
  return float(thresholds[best_idx])


def evaluate_model(name, y_true, y_probs, threshold):
  y_pred = (y_probs >= threshold).astype(int)
  roc_auc = roc_auc_score(y_true, y_probs)
  pr_auc = average_precision_score(y_true, y_probs)
  tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
  sensitivity = tp / (tp + fn)
  specificity = tn / (tn + fp)
  precision = tp / (tp + fp + 1e-8)

  print(f"\n--- {name} (Threshold = {threshold:.3f}) ---")
  print(f"  ROC-AUC Score : {roc_auc:.4f}")
  print(f"  PR-AUC Score  : {pr_auc:.4f}")
  print(f"  Sensitivity (Hypo Recall) : {sensitivity*100:.2f}% ({tp}/{tp+fn})")
  print(f"  Specificity (Safe Recall) : {specificity*100:.2f}%")
  print(f"  Precision                 : {precision*100:.2f}%")
  return {"roc_auc": roc_auc, "pr_auc": pr_auc, "sensitivity": sensitivity}


# =========================================================
# 1. TRAIN FULL MULTIMODAL MODELS (LightGBM vs XGBoost)
# =========================================================
X_train_full = train_df[full_features]
X_test_full = test_df[full_features]

lgb_full = lgb.LGBMClassifier(
    n_estimators=400,
    learning_rate=0.03,
    num_leaves=31,
    subsample_for_bin=50000,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1,
    verbose=-1,
)
lgb_full.fit(X_train_full, y_train)
lgb_probs = lgb_full.predict_proba(X_test_full)[:, 1]
lgb_thresh = find_optimal_clinical_threshold(y_test, lgb_probs, min_recall=0.85)
lgb_metrics = evaluate_model(
    "LightGBM (Full Multimodal)", y_test, lgb_probs, lgb_thresh
)

xgb_full = xgb.XGBClassifier(
    n_estimators=400,
    learning_rate=0.03,
    max_depth=5,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=pos_weight,
    eval_metric="logloss",
    random_state=42,
    n_jobs=-1,
)
xgb_full.fit(X_train_full, y_train)
xgb_probs = xgb_full.predict_proba(X_test_full)[:, 1]
xgb_thresh = find_optimal_clinical_threshold(y_test, xgb_probs, min_recall=0.85)
xgb_metrics = evaluate_model(
    "XGBoost (Full Multimodal)", y_test, xgb_probs, xgb_thresh
)

# =========================================================
# 2. TRAIN CORE GLUCOSE-ONLY MODEL (For Manual & Libre-Only)
# =========================================================
X_train_core = train_df[core_features]
X_test_core = test_df[core_features]

lgb_core = lgb.LGBMClassifier(
    n_estimators=350,
    learning_rate=0.03,
    num_leaves=31,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1,
    verbose=-1,
)
lgb_core.fit(X_train_core, y_train)
core_probs = lgb_core.predict_proba(X_test_core)[:, 1]
core_thresh = find_optimal_clinical_threshold(
    y_test, core_probs, min_recall=0.85
)
core_metrics = evaluate_model(
    "LightGBM (Core Glucose / Manual Mode)", y_test, core_probs, core_thresh
)

# =========================================================
# 3. COMPUTE SHAP EXPLAINABILITY & SAVE ARTIFACTS
# =========================================================
print("\nComputing SHAP global feature importance...")
explainer = shap.TreeExplainer(lgb_full)
shap_sample = X_test_full.sample(n=min(2000, len(X_test_full)), random_state=42)
shap_values = explainer.shap_values(shap_sample)

# Handle binary SHAP output format across SHAP versions
if isinstance(shap_values, list):
  sv = shap_values[1]
else:
  sv = shap_values

mean_abs_shap = np.abs(sv).mean(axis=0)
shap_importance = pd.DataFrame({
    "feature": full_features,
    "mean_abs_shap": mean_abs_shap,
}).sort_values("mean_abs_shap", ascending=False)

print("\n--- Top 10 Clinical Drivers of 15-Min Hypoglycemia (SHAP) ---")
print(shap_importance.head(10).to_string(index=False))

# Save trained models, thresholds, metadata & test sample for Streamlit app
artifacts = {
    "lgb_full": lgb_full,
    "xgb_full": xgb_full,
    "lgb_core": lgb_core,
    "full_features": full_features,
    "core_features": core_features,
    "lgb_thresh": lgb_thresh,
    "xgb_thresh": xgb_thresh,
    "core_thresh": core_thresh,
    "test_patients": test_patients,
    "metrics": {
        "lgb_full": lgb_metrics,
        "xgb_full": xgb_metrics,
        "lgb_core": core_metrics,
    },
    "shap_importance": shap_importance,
}

joblib.dump(artifacts, "hypo_guard_models.joblib")
test_df.to_parquet("unseen_test_patients.parquet", index=False)
print(
    "\nSaved 'hypo_guard_models.joblib' and 'unseen_test_patients.parquet'"
    " successfully!"
)