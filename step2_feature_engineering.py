import glob
import os
import numpy as np
import pandas as pd

print("Step 2: Starting 15-Minute Feature Engineering...")

csv_files = sorted(glob.glob(os.path.join("data", "*.csv")))
with open(csv_files[0], "r") as f:
  sep = ";" if ";" in f.readline() else ","

processed_dfs = []

for f in csv_files:
  df = pd.read_csv(f, sep=sep)
  patient_id = os.path.basename(f).replace(".csv", "")
  df["patient_id"] = patient_id

  # 1. Parse timestamp and sort chronologically
  df["time"] = pd.to_datetime(df["time"])
  df = df.sort_values("time").reset_index(drop=True)

  # 2. Verify continuous 5-minute intervals (prevent leakage across sensor gaps)
  df["dt_prev_15m"] = (df["time"] - df["time"].shift(3)).dt.total_seconds() / 60.0
  df["dt_next_15m"] = (df["time"].shift(-3) - df["time"]).dt.total_seconds() / 60.0

  # 3. Target Variable: Glucose 15 minutes ahead (shift -3 at 5-min intervals)
  df["future_glucose_15m"] = df["glucose"].shift(-3)
  df["target_hypo_15m"] = (df["future_glucose_15m"] < 70.0).astype(int)

  # 4. Glucose Trend, Velocity & Acceleration Features
  df["gluc_lag_5m"] = df["glucose"].shift(1)
  df["gluc_lag_10m"] = df["glucose"].shift(2)
  df["gluc_lag_15m"] = df["glucose"].shift(3)
  df["gluc_lag_30m"] = df["glucose"].shift(6)

  # Rate of Change (mg/dL per minute)
  df["roc_5m"] = (df["glucose"] - df["gluc_lag_5m"]) / 5.0
  df["roc_15m"] = (df["glucose"] - df["gluc_lag_15m"]) / 15.0
  df["roc_30m"] = (df["glucose"] - df["gluc_lag_30m"]) / 30.0

  # Acceleration (is glucose dropping faster now than 15 mins ago?)
  prev_roc_15m = (df["gluc_lag_15m"] - df["gluc_lag_30m"]) / 15.0
  df["gluc_accel_15m"] = df["roc_15m"] - prev_roc_15m

  # Rolling stats (30m = 6 steps, 60m = 12 steps)
  df["gluc_mean_30m"] = df["glucose"].rolling(6).mean()
  df["gluc_std_30m"] = df["glucose"].rolling(6).std()
  df["gluc_min_60m"] = df["glucose"].rolling(12).min()
  df["gluc_max_60m"] = df["glucose"].rolling(12).max()

  # Distance to hypoglycemia threshold (70 mg/dL) & projected linear glucose
  df["dist_to_70"] = df["glucose"] - 70.0
  df["linear_proj_15m"] = df["glucose"] + (df["roc_15m"] * 15.0)

  # 5. Insulin, Carbs & Physical Activity Cumulative Windows
  # 3-hour (36 steps) rolling sum approximates active Bolus IOB & Carb COB
  df["bolus_sum_1h"] = df["bolus_volume_delivered"].rolling(12).sum()
  df["bolus_sum_3h"] = df["bolus_volume_delivered"].rolling(36).sum()
  df["basal_mean_1h"] = df["basal_rate"].rolling(12).mean()

  df["carbs_sum_1h"] = df["carb_input"].rolling(12).sum()
  df["carbs_sum_3h"] = df["carb_input"].rolling(36).sum()

  # Physical exertion (exercise increases insulin sensitivity & drops glucose)
  df["steps_sum_30m"] = df["steps"].rolling(6).sum()
  df["steps_sum_1h"] = df["steps"].rolling(12).sum()
  df["hr_mean_30m"] = df["heart_rate"].rolling(6).mean()
  df["cal_sum_30m"] = df["calories"].rolling(6).sum()

  # 6. Cyclical Time-of-Day Features (Nocturnal Hypoglycemia detection)
  hour_float = df["time"].dt.hour + df["time"].dt.minute / 60.0
  df["hour_sin"] = np.sin(2 * np.pi * hour_float / 24.0)
  df["hour_cos"] = np.cos(2 * np.pi * hour_float / 24.0)

  # 7. Filter strictly valid continuous 15m past & 15m future windows
  valid_df = df[
      (df["dt_prev_15m"] == 15.0) & (df["dt_next_15m"] == 15.0)
  ].dropna()

  processed_dfs.append(valid_df)

final_df = pd.concat(processed_dfs, ignore_index=True)

# Drop helper columns not needed for training
final_df = final_df.drop(columns=["dt_prev_15m", "dt_next_15m"])

output_path = "processed_hypo_15m.parquet"
final_df.to_parquet(output_path, index=False)

print(f"\nSuccessfully created '{output_path}'!")
print(f"Total Valid Training Samples: {len(final_df):,}")
print(
    "Total Features Created:"
    f" {len(final_df.columns) - 4} (excluding time, patient_id, targets)"
)
print(
    f"15-Min Hypoglycemia Events (target=1): {final_df['target_hypo_15m'].sum():,}"
    f" ({final_df['target_hypo_15m'].mean()*100:.2f}%)"
)