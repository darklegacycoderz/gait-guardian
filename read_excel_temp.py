import pandas as pd
import os

os.chdir(r"C:\Users\Admin\Downloads\gait_guardian")

df = pd.read_excel("data/label_parameters_abnormal.xlsx", sheet_name="Machine automatic")

print("=== Column Names ===")
for i, col in enumerate(df.columns):
    print(f"  {i}: {repr(col)}")

print("\n=== Row where NO. == '001' ===")
# Try matching as string
row = df[df['NO.'].astype(str).str.strip() == '001']
if row.empty:
    # Try as int
    row = df[df['NO.'] == 1]
if row.empty:
    print("No exact match found. Showing first 5 rows of NO. column:")
    print(df['NO.'].head(10))
else:
    print("\n=== All column values for video 001 ===")
    for col in df.columns:
        val = row[col].values[0]
        print(f"  {col}: {val}")

    print("\n=== Gait abnormal(golden) for 001 ===")
    golden_cols = [c for c in df.columns if 'golden' in str(c).lower()]
    if golden_cols:
        for c in golden_cols:
            print(f"  {c}: {row[c].values[0]}")
    else:
        abnormal_cols = [c for c in df.columns if 'abnormal' in str(c).lower()]
        print(f"No 'golden' column found. Abnormal-related columns: {abnormal_cols}")
        for c in abnormal_cols:
            print(f"  {c}: {row[c].values[0]}")
