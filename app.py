from datetime import datetime
from fpdf import FPDF
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap
import streamlit as st

# =========================================================
# PAGE CONFIG & STYLING
# =========================================================
st.set_page_config(
    page_title="HYPO-GUARD | 15-Min Hypoglycemia Forecast",
    page_icon="🩸",
    layout="wide",
)

st.markdown(
    """
<style>
    .metric-card {
        background-color: #f8f9fa;
        border-radius: 10px;
        padding: 15px;
        border-left: 5px solid #2b5876;
    }
    .alert-high {
        background-color: #ffe6e6;
        border-left: 6px solid #d90429;
        padding: 16px;
        border-radius: 8px;
        color: #800016;
        font-weight: 600;
    }
    .alert-safe {
        background-color: #e6f9ed;
        border-left: 6px solid #2b9348;
        padding: 16px;
        border-radius: 8px;
        color: #14532d;
        font-weight: 600;
    }
</style>
""",
    unsafe_allow_html=True,
)


# =========================================================
# LOAD MODELS & DATA (CACHED)
# =========================================================
@st.cache_resource
def load_artifacts():
  artifacts = joblib.load("hypo_guard_models.joblib")
  explainer = shap.TreeExplainer(artifacts["lgb_full"])
  return artifacts, explainer


@st.cache_data
def load_test_data():
  return pd.read_parquet("unseen_test_patients.parquet")


artifacts, explainer = load_artifacts()
test_df = load_test_data()

lgb_full = artifacts["lgb_full"]
xgb_full = artifacts["xgb_full"]
lgb_core = artifacts["lgb_core"]
full_features = artifacts["full_features"]
core_features = artifacts["core_features"]
xgb_thresh = artifacts["xgb_thresh"]
lgb_thresh = artifacts["lgb_thresh"]
core_thresh = artifacts["core_thresh"]
metrics = artifacts["metrics"]
shap_importance = artifacts["shap_importance"]


# =========================================================
# HELPER: GENERATE CLINICAL DOCTOR PDF REPORT
# =========================================================
def generate_doctor_pdf(patient_id, p_df, model_choice):
  pdf = FPDF()
  pdf.add_page()

  # Header
  pdf.set_fill_color(24, 58, 90)
  pdf.rect(0, 0, 210, 28, "F")
  pdf.set_text_color(255, 255, 255)
  pdf.set_font("Helvetica", "B", 16)
  pdf.cell(0, 12, "HYPO-GUARD | Clinical Glycemic & 15-Min Risk Report", ln=True)
  pdf.set_font("Helvetica", "", 10)
  pdf.cell(
      0,
      6,
      f"Patient ID: {patient_id}   |   Model: {model_choice}   |   Generated:"
      f" {datetime.now().strftime('%Y-%m-%d %H:%M')}",
      ln=True,
  )

  pdf.ln(10)
  pdf.set_text_color(20, 20, 20)

  # Summary Metrics
  total_pts = len(p_df)
  mean_gluc = p_df["glucose"].mean()
  std_gluc = p_df["glucose"].std()
  cv_pct = (std_gluc / mean_gluc) * 100
  tir = ((p_df["glucose"] >= 70) & (p_df["glucose"] <= 180)).mean() * 100
  tbr = (p_df["glucose"] < 70).mean() * 100
  tar = (p_df["glucose"] > 180).mean() * 100
  predicted_alerts = p_df["pred_alert"].sum()
  actual_hypos = p_df["target_hypo_15m"].sum()

  pdf.set_font("Helvetica", "B", 12)
  pdf.cell(0, 8, "1. Glycemic Control & Time-in-Range (TIR) Summary", ln=True)
  pdf.set_font("Helvetica", "", 10)
  pdf.cell(
      95,
      7,
      f"Mean Glucose: {mean_gluc:.1f} mg/dL (SD: {std_gluc:.1f})",
      border=1,
  )
  pdf.cell(95, 7, f"Glycemic Variability (CV%): {cv_pct:.1f}%", border=1, ln=True)
  pdf.cell(
      95, 7, f"Time in Range (70-180 mg/dL): {tir:.1f}%", border=1
  )
  pdf.cell(
      95,
      7,
      f"Time Below Range (<70 mg/dL): {tbr:.1f}% | Above: {tar:.1f}%",
      border=1,
      ln=True,
  )
  pdf.cell(
      95,
      7,
      f"15-Min Early Alerts Triggered: {predicted_alerts:,}",
      border=1,
  )
  pdf.cell(
      95,
      7,
      f"Actual Hypoglycemia Windows: {actual_hypos:,}",
      border=1,
      ln=True,
  )

  pdf.ln(6)
  pdf.set_font("Helvetica", "B", 12)
  pdf.cell(
      0,
      8,
      "2. Nocturnal vs. Daytime Hypoglycemia Risk Distribution",
      ln=True,
  )
  p_df["hour"] = pd.to_datetime(p_df["time"]).dt.hour
  nocturnal_df = p_df[(p_df["hour"] >= 0) & (p_df["hour"] < 6)]
  day_df = p_df[(p_df["hour"] >= 6)]
  noc_rate = nocturnal_df["target_hypo_15m"].mean() * 100 if len(nocturnal_df) else 0
  day_rate = day_df["target_hypo_15m"].mean() * 100 if len(day_df) else 0

  pdf.set_font("Helvetica", "", 10)
  pdf.multi_cell(
      0,
      6,
      f"- Nocturnal Window (12:00 AM - 06:00 AM): {noc_rate:.2f}% hypoglycemia"
      f" incidence.\n- Daytime Window (06:00 AM - 12:00 AM): {day_rate:.2f}%"
      " hypoglycemia incidence.",
  )

  pdf.ln(4)
  pdf.set_font("Helvetica", "B", 12)
  pdf.cell(0, 8, "3. Top Clinical Risk Drivers (SHAP Attribution)", ln=True)
  pdf.set_font("Helvetica", "", 10)
  for _, row in shap_importance.head(5).iterrows():
    pdf.cell(
        0,
        6,
        f"- {row['feature']}: Mean |SHAP| Impact = {row['mean_abs_shap']:.4f}",
        ln=True,
    )

  pdf.ln(6)
  pdf.set_font("Helvetica", "I", 9)
  pdf.set_text_color(90, 90, 90)
  pdf.multi_cell(
      0,
      5,
      "Clinical Decision Support Notice: HYPO-GUARD provides a 15-minute"
      " predictive warning based on CGM velocity, insulin/carb windows, and"
      " activity trends. Always confirm with capillary blood glucose before"
      " treatment decisions.",
  )

  return bytes(pdf.output())


# =========================================================
# SIDEBAR: MODEL & PATIENT CONTROLS
# =========================================================
st.sidebar.title("🩸 HYPO-GUARD")
st.sidebar.caption("15-Minute Predictive Hypoglycemia Prevention Engine")

model_choice = st.sidebar.selectbox(
    "Select Prediction Engine",
    [
        "XGBoost Multimodal (ROC-AUC: 0.9922)",
        "LightGBM Multimodal (ROC-AUC: 0.9916)",
        "LightGBM Core Glucose-Only (Manual / Libre-Only)",
    ],
)

selected_patient = st.sidebar.selectbox(
    "Select Unseen Test Patient (Holdout Cohort)",
    artifacts["test_patients"],
)

st.sidebar.markdown("---")
st.sidebar.subheader("Unseen Cohort Validation")
st.sidebar.metric("XGBoost ROC-AUC", f"{metrics['xgb_full']['roc_auc']:.4f}")
st.sidebar.metric(
    "Hypo Sensitivity (15m Lead)",
    f"{metrics['xgb_full']['sensitivity']*100:.2f}%",
)
st.sidebar.metric(
    "Core Glucose-Only Sensitivity",
    f"{metrics['lgb_core']['sensitivity']*100:.2f}%",
)

# Filter selected patient data & score all rows
p_df = (
    test_df[test_df["patient_id"] == selected_patient]
    .sort_values("time")
    .reset_index(drop=True)
)

if "XGBoost" in model_choice:
  p_df["risk_prob"] = xgb_full.predict_proba(p_df[full_features])[:, 1]
  active_thresh = xgb_thresh
elif "Multimodal" in model_choice:
  p_df["risk_prob"] = lgb_full.predict_proba(p_df[full_features])[:, 1]
  active_thresh = lgb_thresh
else:
  p_df["risk_prob"] = lgb_core.predict_proba(p_df[core_features])[:, 1]
  active_thresh = core_thresh

p_df["pred_alert"] = (p_df["risk_prob"] >= active_thresh).astype(int)

# =========================================================
# MAIN HEADER & TABS
# =========================================================
st.title("🩸 HYPO-GUARD: 15-Minute Hypoglycemia Early Warning System")
st.caption(
    "Software-based predictive CGM & manual finger-prick analytics with"
    " real-time SHAP clinical explainability"
)

tab1, tab2, tab3, tab4 = st.tabs([
    "📈 Live CGM Replay & SHAP",
    "💉 Manual Finger-Prick Mode",
    "📂 Upload LibreView / CGM CSV",
    "📄 Doctor PDF Report",
])

# =========================================================
# TAB 1: LIVE CGM REPLAY & PER-POINT SHAP EXPLAINER
# =========================================================
with tab1:
  col_ctrl1, col_ctrl2 = st.columns([3, 1])
  with col_ctrl1:
    # Default to an interesting hypoglycemia onset index if available
    hypo_indices = p_df.index[p_df["target_hypo_15m"] == 1].tolist()
    default_idx = hypo_indices[0] if hypo_indices else min(50, len(p_df) - 1)
    idx = st.slider(
        "Scrub Sensor Timeline (5-Minute Intervals)",
        min_value=12,
        max_value=len(p_df) - 1,
        value=int(default_idx),
    )
  with col_ctrl2:
    if st.button("⚡ Jump to Next Hypo Onset"):
      future_hypos = [i for i in hypo_indices if i > idx]
      if future_hypos:
        idx = future_hypos[0]

  current_row = p_df.iloc[idx]
  risk_pct = current_row["risk_prob"] * 100
  is_alert = current_row["pred_alert"] == 1

  # Alert Banner
  if is_alert:
    st.markdown(
        f"<div class='alert-high'>🚨 HIGH HYPOGLYCEMIA RISK IN 15 MINUTES"
        f" ({risk_pct:.1f}% Probability) — Current Glucose:"
        f" {current_row['glucose']:.0f} mg/dL | Velocity:"
        f" {current_row['roc_5m']:+.2f} mg/dL/min. Recommend 15g fast-acting"
        " carbs & finger-prick check.</div>",
        unsafe_allow_html=True,
    )
  else:
    st.markdown(
        f"<div class='alert-safe'>✅ GLYCEMIC TRAJECTORY SAFE ({risk_pct:.1f}%"
        f" Risk) — Current Glucose: {current_row['glucose']:.0f} mg/dL |"
        f" Projected 15-Min Glucose: {current_row['linear_proj_15m']:.0f}"
        " mg/dL</div>",
        unsafe_allow_html=True,
    )

  st.write("")
  m1, m2, m3, m4, m5 = st.columns(5)
  m1.metric("Current Glucose (t)", f"{current_row['glucose']:.0f} mg/dL")
  m2.metric(
      "Actual Glucose (t+15m)",
      f"{current_row['future_glucose_15m']:.0f} mg/dL",
      delta=f"{current_row['future_glucose_15m'] - current_row['glucose']:+.0f} mg/dL",
  )
  m3.metric("5-Min Velocity", f"{current_row['roc_5m']:+.2f} mg/dL/m")
  m4.metric("3-Hr Bolus IOB", f"{current_row['bolus_sum_3h']:.2f} U")
  m5.metric("30-Min Steps", f"{current_row['steps_sum_30m']:.0f}")

  # Plot 4-Hour Window around current timestamp
  window_df = p_df.iloc[max(0, idx - 36) : min(len(p_df), idx + 12)]
  fig = go.Figure()
  fig.add_trace(
      go.Scatter(
          x=window_df["time"],
          y=window_df["glucose"],
          mode="lines+markers",
          name="CGM Glucose (mg/dL)",
          line=dict(color="#1d3557", width=3),
      )
  )
  # Highlight predicted alert points
  alert_pts = window_df[window_df["pred_alert"] == 1]
  fig.add_trace(
      go.Scatter(
          x=alert_pts["time"],
          y=alert_pts["glucose"],
          mode="markers",
          name="15-Min Early Warning Triggered",
          marker=dict(color="#e63946", size=10, symbol="diamond"),
      )
  )
  # Current cursor vertical line
  fig.add_vline(
      x=current_row["time"], line_width=2, line_dash="dash", line_color="#f77f00"
  )
  fig.add_hline(
      y=70,
      line_dash="dot",
      line_color="red",
      annotation_text="Hypoglycemia Threshold (70 mg/dL)",
  )
  fig.update_layout(
      title=f"Patient {selected_patient} — CGM Trajectory & 15-Min Early Warnings",
      xaxis_title="Timestamp",
      yaxis_title="Glucose (mg/dL)",
      height=380,
      margin=dict(l=20, r=20, t=45, b=20),
  )
  st.plotly_chart(fig, use_container_width=True)

  # Local SHAP Explainability for the exact selected timestamp
  st.subheader("🔍 Clinical Explainability: Why Did the Model Predict This?")
  row_X = p_df.loc[[idx], full_features]
  sv = explainer.shap_values(row_X)
  sv_row = sv[1][0] if isinstance(sv, list) else sv[0]

  shap_df = pd.DataFrame({
      "Feature": full_features,
      "Value": row_X.iloc[0].values,
      "SHAP_Impact": sv_row,
  })
  shap_df["Abs_Impact"] = shap_df["SHAP_Impact"].abs()
  top_local = shap_df.sort_values("Abs_Impact", ascending=False).head(8)

  fig_shap = go.Figure(
      go.Bar(
          x=top_local["SHAP_Impact"][::-1],
          y=[
              f"{r['Feature']} ({r['Value']:.2f})"
              for _, r in top_local[::-1].iterrows()
          ],
          orientation="h",
          marker_color=[
              "#e63946" if v > 0 else "#2a9d8f"
              for v in top_local["SHAP_Impact"][::-1]
          ],
      )
  )
  fig_shap.update_layout(
      title="Top Feature Contributions (Red = Increases Hypo Risk | Teal = Protective)",
      xaxis_title="SHAP Log-Odds Contribution",
      height=320,
      margin=dict(l=20, r=20, t=40, b=20),
  )
  st.plotly_chart(fig_shap, use_container_width=True)

# =========================================================
# TAB 2: MANUAL FINGER-PRICK ENTRY MODE
# =========================================================
with tab2:
  st.subheader("💉 Manual Finger-Prick Blood Glucose Entry (No CGM Required)")
  st.write(
      "Enter recent capillary finger-prick readings to forecast 15-minute"
      " hypoglycemia risk using the **Core Glucose Dynamics Engine**."
  )

  c1, c2, c3, c4 = st.columns(4)
  g_30m = c1.number_input("Glucose 30 mins ago (mg/dL)", 40, 450, 118)
  g_15m = c2.number_input("Glucose 15 mins ago (mg/dL)", 40, 450, 96)
  g_now = c3.number_input("Current Glucose NOW (mg/dL)", 40, 450, 81)
  check_hour = c4.slider("Current Hour of Day (0-23)", 0, 23, 2)

  if st.button("Run 15-Minute Hypoglycemia Forecast", type="primary"):
    roc_15 = (g_now - g_15m) / 15.0
    roc_30 = (g_now - g_30m) / 30.0
    prev_roc_15 = (g_15m - g_30m) / 15.0
    accel_15 = roc_15 - prev_roc_15
    g_5m = g_now - (roc_15 * 5.0)
    g_10m = g_now - (roc_15 * 10.0)
    vals = [g_30m, g_15m, g_10m, g_5m, g_now]

    manual_input = pd.DataFrame([{
        "glucose": g_now,
        "gluc_lag_5m": g_5m,
        "gluc_lag_10m": g_10m,
        "gluc_lag_15m": g_15m,
        "gluc_lag_30m": g_30m,
        "roc_5m": roc_15,
        "roc_15m": roc_15,
        "roc_30m": roc_30,
        "gluc_accel_15m": accel_15,
        "gluc_mean_30m": np.mean(vals),
        "gluc_std_30m": np.std(vals),
        "gluc_min_60m": min(vals),
        "gluc_max_60m": max(vals),
        "dist_to_70": g_now - 70.0,
        "linear_proj_15m": g_now + (roc_15 * 15.0),
        "hour_sin": np.sin(2 * np.pi * check_hour / 24.0),
        "hour_cos": np.cos(2 * np.pi * check_hour / 24.0),
    }])

    prob = lgb_core.predict_proba(manual_input[core_features])[0, 1]
    proj_15 = g_now + (roc_15 * 15.0)

    st.markdown("---")
    if prob >= core_thresh or proj_15 < 70:
      st.error(
          f"🚨 **15-MINUTE HYPOGLYCEMIA WARNING (Risk Score: {prob*100:.1f}%)**"
          f"\n\nYour glucose is dropping at **{roc_15:+.2f} mg/dL/min** and is"
          f" projected to reach **{proj_15:.0f} mg/dL** in 15 minutes. Follow"
          " the 15-15 Rule (15g fast-acting glucose, re-check in 15 mins)."
      )
    else:
      st.success(
          f"✅ **LOW RISK (Risk Score: {prob*100:.1f}%)**\n\nCurrent drop rate"
          f" is **{roc_15:+.2f} mg/dL/min**; projected 15-minute glucose is"
          f" **{proj_15:.0f} mg/dL**."
      )

# =========================================================
# TAB 3: UPLOAD ANONYMIZED LIBREVIEW / CGM CSV REPORT
# =========================================================
with tab3:
  st.subheader("📂 Upload Anonymized CGM / LibreView CSV Report")
  st.write(
      "Upload any anonymized CGM CSV file containing timestamp and glucose"
      " columns to run batch 15-minute hypoglycemia risk detection."
  )
  uploaded = st.file_uploader("Choose CSV file", type=["csv"])

  if uploaded is not None:
    raw_bytes = uploaded.getvalue().decode("utf-8", errors="ignore")
    sep = ";" if ";" in raw_bytes.splitlines()[0] else ","
    up_df = pd.read_csv(uploaded, sep=sep)

    # Auto-detect glucose and time columns
    g_cols = [c for c in up_df.columns if "gluc" in c.lower()]
    t_cols = [
        c for c in up_df.columns if "time" in c.lower() or "date" in c.lower()
    ]

    if not g_cols or not t_cols:
      st.error(
          f"Could not auto-detect time/glucose columns. Found: {list(up_df.columns)}"
      )
    else:
      g_col, t_col = g_cols[0], t_cols[0]
      up_df["time"] = pd.to_datetime(up_df[t_col], errors="coerce")
      up_df["glucose"] = pd.to_numeric(up_df[g_col], errors="coerce")
      up_df = up_df.dropna(subset=["time", "glucose"]).sort_values("time").reset_index(drop=True)

      # Compute Core Glucose features
      up_df["gluc_lag_5m"] = up_df["glucose"].shift(1)
      up_df["gluc_lag_10m"] = up_df["glucose"].shift(2)
      up_df["gluc_lag_15m"] = up_df["glucose"].shift(3)
      up_df["gluc_lag_30m"] = up_df["glucose"].shift(6)
      up_df["roc_5m"] = (up_df["glucose"] - up_df["gluc_lag_5m"]) / 5.0
      up_df["roc_15m"] = (up_df["glucose"] - up_df["gluc_lag_15m"]) / 15.0
      up_df["roc_30m"] = (up_df["glucose"] - up_df["gluc_lag_30m"]) / 30.0
      prev_roc = (up_df["gluc_lag_15m"] - up_df["gluc_lag_30m"]) / 15.0
      up_df["gluc_accel_15m"] = up_df["roc_15m"] - prev_roc
      up_df["gluc_mean_30m"] = up_df["glucose"].rolling(6).mean()
      up_df["gluc_std_30m"] = up_df["glucose"].rolling(6).std()
      up_df["gluc_min_60m"] = up_df["glucose"].rolling(12).min()
      up_df["gluc_max_60m"] = up_df["glucose"].rolling(12).max()
      up_df["dist_to_70"] = up_df["glucose"] - 70.0
      up_df["linear_proj_15m"] = up_df["glucose"] + (up_df["roc_15m"] * 15.0)
      hr_f = up_df["time"].dt.hour + up_df["time"].dt.minute / 60.0
      up_df["hour_sin"] = np.sin(2 * np.pi * hr_f / 24.0)
      up_df["hour_cos"] = np.cos(2 * np.pi * hr_f / 24.0)

      scored_df = up_df.dropna(subset=core_features).copy()
      scored_df["hypo_risk_prob"] = lgb_core.predict_proba(
          scored_df[core_features]
      )[:, 1]
      scored_df["early_warning"] = (
          scored_df["hypo_risk_prob"] >= core_thresh
      ).astype(int)

      st.success(
          f"Processed {len(scored_df):,} readings! Detected"
          f" **{scored_df['early_warning'].sum():,}** 15-minute early warning"
          " windows."
      )
      st.dataframe(
          scored_df[
              ["time", "glucose", "roc_15m", "hypo_risk_prob", "early_warning"]
          ].head(30)
      )

# =========================================================
# TAB 4: AUTOMATED DOCTOR PDF REPORT GENERATOR
# =========================================================
with tab4:
  st.subheader(f"📄 Automated Clinical Report — Patient {selected_patient}")
  st.write(
      "Generates a structured clinical PDF summary containing Time-in-Range"
      " (TIR), Glycemic Variability (CV%), Nocturnal vs. Daytime Hypoglycemia"
      " breakdown, and top SHAP risk drivers for physician review."
  )

  pdf_bytes = generate_doctor_pdf(selected_patient, p_df, model_choice)
  st.download_button(
      label=f"⬇️ Download Clinical PDF Report ({selected_patient})",
      data=pdf_bytes,
      file_name=f"HYPO_GUARD_Report_{selected_patient}.pdf",
      mime="application/pdf",
      type="primary",
  )