import glob
import os
import pandas as pd

# 1. Load all patient CSV files from the 'data' folder
csv_files = sorted(glob.glob(os.path.join("data", "*.csv")))
print(f"Total CSV files found: {len(csv_files)}")

if not csv_files:
  print("ERROR: 'data' folder-la CSV files illa! Path check pannunga.")
  exit()

# 2. Inspect the first file's structure (handles both ',' and ';' delimiters)
with open(csv_files[0], "r") as f:
  first_line = f.readline()
sep = ";" if ";" in first_line else ","
print(f"Detected CSV delimiter: '{sep}'")

sample_df = pd.read_csv(csv_files[0], sep=sep)
print("\n--- Columns in Dataset ---")
print(list(sample_df.columns))

print("\n--- First 5 Rows (Sample Patient) ---")
print(sample_df.head())

# 3. Combine all patients to check overall dataset health
all_dfs = []
for f in csv_files:
  df = pd.read_csv(f, sep=sep)
  df["patient_id"] = os.path.basename(f).replace(".csv", "")
  all_dfs.append(df)

full_df = pd.concat(all_dfs, ignore_index=True)
print(f"\nTotal Combined Rows across all patients: {len(full_df):,}")

# 4. Check missing values per column
print("\n--- Missing Values Count ---")
print(full_df.isnull().sum())

# 5. Check Hypoglycemia (< 70 mg/dL) distribution
glucose_col = [c for c in full_df.columns if "gluc" in c.lower()][0]
hypo_count = (full_df[glucose_col] < 70).sum()
total_valid = full_df[glucose_col].notnull().sum()
print(f"\nGlucose Column Detected: '{glucose_col}'")
print(
    f"Hypoglycemia Readings (< 70 mg/dL): {hypo_count:,} out of"
    f" {total_valid:,} ({hypo_count/total_valid*100:.2f}%)"
)