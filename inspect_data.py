import json
import sys
import os

# ============ INSPECT JSON ============
print("=" * 60)
print("keyPoints.json Structure")
print("=" * 60)

json_path = r"C:\Users\Admin\Downloads\gait_guardian\data\keyPoints.json"
try:
    with open(json_path, 'r') as f:
        data = json.load(f)

    print(f"File size: {os.path.getsize(json_path) / (1024*1024):.2f} MB")
    print(f"Top-level type: {type(data).__name__}")

    if isinstance(data, dict):
        keys = list(data.keys())
        print(f"Number of top-level keys: {len(keys)}")
        print(f"First 10 keys: {keys[:10]}")
        if len(keys) > 10:
            print(f"Last 5 keys: {keys[-5:]}")

        # Inspect first key deeply
        for i, key in enumerate(keys[:3]):
            val = data[key]
            print(f"\n--- Key [{i}]: '{key}' ---")
            print(f"  Type: {type(val).__name__}")
            if isinstance(val, dict):
                sub_keys = list(val.keys())
                print(f"  Sub-keys ({len(sub_keys)}): {sub_keys[:20]}")
                for sk in sub_keys[:3]:
                    sv = val[sk]
                    desc = f"type={type(sv).__name__}"
                    if isinstance(sv, list):
                        desc += f", len={len(sv)}"
                        if len(sv) > 0:
                            desc += f", elem_type={type(sv[0]).__name__}"
                            desc += f", sample={str(sv[0])[:150]}"
                    elif isinstance(sv, dict):
                        desc += f", keys={list(sv.keys())[:10]}"
                    else:
                        desc += f", value={str(sv)[:150]}"
                    print(f"    '{sk}': {desc}")
            elif isinstance(val, list):
                print(f"  Length: {len(val)}")
                if len(val) > 0:
                    print(f"  First elem type: {type(val[0]).__name__}")
                    print(f"  First elem: {str(val[0])[:300]}")
                    if isinstance(val[0], dict):
                        print(f"  First elem keys: {list(val[0].keys())}")
                    if len(val) > 1 and isinstance(val[1], dict):
                        print(f"  Second elem keys: {list(val[1].keys())}")
            else:
                print(f"  Value: {str(val)[:300]}")
    elif isinstance(data, list):
        print(f"Length: {len(data)}")
        for i in range(min(3, len(data))):
            elem = data[i]
            print(f"\n--- Element [{i}] ---")
            print(f"  Type: {type(elem).__name__}")
            if isinstance(elem, dict):
                print(f"  Keys: {list(elem.keys())}")
                for k in list(elem.keys())[:5]:
                    v = elem[k]
                    desc = f"type={type(v).__name__}"
                    if isinstance(v, list):
                        desc += f", len={len(v)}"
                        if len(v) > 0:
                            desc += f", sample={str(v[0])[:100]}"
                    elif isinstance(v, dict):
                        desc += f", keys={list(v.keys())[:10]}"
                    else:
                        desc += f", value={str(v)[:100]}"
                    print(f"    '{k}': {desc}")
            elif isinstance(elem, list):
                print(f"  Length: {len(elem)}")
                print(f"  Sample: {str(elem[:3])[:300]}")
            else:
                print(f"  Value: {str(elem)[:300]}")
except Exception as e:
    print(f"Error reading JSON: {e}")

# ============ INSPECT XLSX FILES ============
try:
    import openpyxl
    has_openpyxl = True
except ImportError:
    has_openpyxl = False

try:
    import pandas as pd
    has_pandas = True
except ImportError:
    has_pandas = False

xlsx_files = [
    "label_parameters_abnormal.xlsx",
    "yousuf_severity.xlsx",
    "kass_severity.xlsx",
    "kass_frames.xlsx",
    "DatasetLabelling Kass.xlsx",
]

data_dir = r"C:\Users\Admin\Downloads\gait_guardian\data"

if has_pandas:
    for fname in xlsx_files:
        fpath = os.path.join(data_dir, fname)
        print("\n" + "=" * 60)
        print(f"XLSX: {fname}")
        print("=" * 60)
        if not os.path.exists(fpath):
            print("  FILE NOT FOUND")
            continue
        try:
            xls = pd.ExcelFile(fpath)
            print(f"  Sheet names: {xls.sheet_names}")
            for sheet in xls.sheet_names:
                df = pd.read_excel(fpath, sheet_name=sheet)
                print(f"\n  Sheet: '{sheet}'")
                print(f"    Shape: {df.shape} (rows x cols)")
                print(f"    Columns ({len(df.columns)}): {list(df.columns)}")
                print(f"    Dtypes:")
                for col in df.columns:
                    print(f"      {col}: {df[col].dtype}")
                print(f"    First 5 rows:")
                print(df.head().to_string(max_colwidth=50))
                print(f"    Null counts:")
                nulls = df.isnull().sum()
                for col in df.columns:
                    if nulls[col] > 0:
                        print(f"      {col}: {nulls[col]} nulls")
                if nulls.sum() == 0:
                    print(f"      No nulls")
        except Exception as e:
            print(f"  Error: {e}")
elif has_openpyxl:
    print("\nUsing openpyxl (pandas not available)")
    for fname in xlsx_files:
        fpath = os.path.join(data_dir, fname)
        print(f"\n{'='*60}")
        print(f"XLSX: {fname}")
        print("=" * 60)
        if not os.path.exists(fpath):
            print("  FILE NOT FOUND")
            continue
        try:
            wb = openpyxl.load_workbook(fpath, read_only=True)
            print(f"  Sheets: {wb.sheetnames}")
            for sn in wb.sheetnames:
                ws = wb[sn]
                print(f"\n  Sheet: '{sn}', dims: {ws.dimensions}")
                rows = list(ws.iter_rows(max_row=6, values_only=True))
                if rows:
                    print(f"    Header: {rows[0]}")
                    for r in rows[1:]:
                        print(f"    Row: {r}")
            wb.close()
        except Exception as e:
            print(f"  Error: {e}")
else:
    print("\nNeither pandas nor openpyxl available!")
