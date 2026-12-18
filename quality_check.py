import pandas as pd
import numpy as np
import json

DATA_PATH = r"d:\ibmproject\data.csv"
df_raw = pd.read_csv(DATA_PATH)

report = {}

# ── 1. Shape ──────────────────────────────────────────────────────────────
report["original_rows"] = int(df_raw.shape[0])
report["original_cols"] = int(df_raw.shape[1])

# ── 2. Missing values ─────────────────────────────────────────────────────
missing = df_raw.isnull().sum()
report["missing"] = {col: int(v) for col, v in missing.items()}
report["total_missing"] = int(missing.sum())

# ── 3. Duplicates ─────────────────────────────────────────────────────────
dup_mask = df_raw.duplicated()
report["duplicate_count"] = int(dup_mask.sum())
if dup_mask.sum() > 0:
    report["duplicate_rows"] = df_raw[dup_mask].to_dict(orient="records")
else:
    report["duplicate_rows"] = []

# ── 4. Data types ─────────────────────────────────────────────────────────
report["dtypes"] = {col: str(dtype) for col, dtype in df_raw.dtypes.items()}

# ── 5. Numeric outliers (IQR method) ─────────────────────────────────────
numeric_cols = ["age", "bmi", "children", "charges"]
outlier_report = {}
for col in numeric_cols:
    Q1 = df_raw[col].quantile(0.25)
    Q3 = df_raw[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    outliers = df_raw[(df_raw[col] < lower) | (df_raw[col] > upper)]
    outlier_report[col] = {
        "count": int(len(outliers)),
        "lower_bound": round(float(lower), 2),
        "upper_bound": round(float(upper), 2),
        "min": round(float(df_raw[col].min()), 2),
        "max": round(float(df_raw[col].max()), 2),
        "examples": outliers[col].head(5).round(2).tolist()
    }
report["outliers"] = outlier_report

# ── 6. Categorical value consistency ─────────────────────────────────────
cat_cols = ["sex", "smoker", "region"]
cat_report = {}
for col in cat_cols:
    vals = df_raw[col].str.strip().str.lower()
    whitespace_issues = int((df_raw[col] != vals).sum())
    value_counts = df_raw[col].value_counts().to_dict()
    unexpected = []
    expected = {
        "sex":    ["male", "female"],
        "smoker": ["yes", "no"],
        "region": ["northeast", "northwest", "southeast", "southwest"]
    }
    for v in df_raw[col].unique():
        if v not in expected[col]:
            unexpected.append(v)
    cat_report[col] = {
        "unique_values": list(df_raw[col].unique()),
        "value_counts": {str(k): int(v) for k, v in value_counts.items()},
        "whitespace_issues": whitespace_issues,
        "unexpected_values": unexpected
    }
report["categoricals"] = cat_report

# ── 7. Numeric range sanity checks ───────────────────────────────────────
sanity = {}
sanity["age_out_of_range"]      = int(((df_raw["age"] < 0) | (df_raw["age"] > 120)).sum())
sanity["bmi_out_of_range"]      = int(((df_raw["bmi"] < 10) | (df_raw["bmi"] > 100)).sum())
sanity["children_negative"]     = int((df_raw["children"] < 0).sum())
sanity["charges_negative"]      = int((df_raw["charges"] < 0).sum())
sanity["charges_zero"]          = int((df_raw["charges"] == 0).sum())
report["sanity"] = sanity

# ── 8. Summary ───────────────────────────────────────────────────────────
issues_found = []
if report["total_missing"] > 0:
    issues_found.append(f"{report['total_missing']} missing values found")
if report["duplicate_count"] > 0:
    issues_found.append(f"{report['duplicate_count']} duplicate rows found")
for col, o in outlier_report.items():
    if o["count"] > 0:
        issues_found.append(f"{o['count']} IQR outliers in '{col}'")
for col, c in cat_report.items():
    if c["whitespace_issues"] > 0:
        issues_found.append(f"{c['whitespace_issues']} whitespace issues in '{col}'")
    if c["unexpected_values"]:
        issues_found.append(f"Unexpected values in '{col}': {c['unexpected_values']}")
for k, v in sanity.items():
    if v > 0:
        issues_found.append(f"Sanity fail: {k} = {v} rows")

report["issues_found"] = issues_found
report["is_clean_after_dedup"] = (len([i for i in issues_found if "duplicate" not in i]) == 0)

# ── Save ─────────────────────────────────────────────────────────────────
with open(r"d:\ibmproject\quality_report.json", "w") as f:
    json.dump(report, f, indent=2)

print("=== DATA QUALITY REPORT ===")
print(f"Shape           : {report['original_rows']} rows x {report['original_cols']} cols")
print(f"Missing values  : {report['total_missing']}")
print(f"Duplicates      : {report['duplicate_count']}")
print(f"Dtypes          : {report['dtypes']}")
print()
print("--- Outliers (IQR method) ---")
for col, o in outlier_report.items():
    print(f"  {col:12s}: {o['count']} outliers | bounds [{o['lower_bound']}, {o['upper_bound']}] | actual range [{o['min']}, {o['max']}]")
print()
print("--- Categorical checks ---")
for col, c in cat_report.items():
    print(f"  {col:10s}: values={c['unique_values']}, whitespace={c['whitespace_issues']}, unexpected={c['unexpected_values']}")
print()
print("--- Sanity checks ---")
for k, v in sanity.items():
    status = "OK" if v == 0 else f"FAIL ({v} rows)"
    print(f"  {k:30s}: {status}")
print()
print("--- Issues summary ---")
if issues_found:
    for i in issues_found:
        print(f"  [!] {i}")
else:
    print("  No issues found.")
print()
print("Clean after dedup:", report["is_clean_after_dedup"])
