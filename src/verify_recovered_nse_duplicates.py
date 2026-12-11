
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "data" / "raw" / "recovered_nse"
OUTPUT_DIR = ROOT / "data" / "processed" / "recovered_nse_audit"

REPORT = OUTPUT_DIR / "duplicate_full_field_verification.csv"

if REPORT.exists():
    raise FileExistsError(
        f"Report already exists; refusing to overwrite: {REPORT}"
    )

results = []

for path in sorted(SOURCE_DIR.rglob("*.csv")):
    if path.name.lower() == "manifest.csv":
        continue

    try:
        df = pd.read_csv(path, dtype=str)
    except pd.errors.EmptyDataError:
        continue

    if df.empty:
        continue

    df.columns = [str(c).strip() for c in df.columns]

    if "Date" not in df.columns:
        continue

    df["Date"] = pd.to_datetime(
        df["Date"].astype(str).str.strip(),
        format="%d-%b-%Y",
        errors="coerce",
    )

    df = df.dropna(subset=["Date"])

    duplicate_dates = df.loc[
        df.duplicated(subset=["Date"], keep=False), "Date"
    ].drop_duplicates()

    compare_columns = [
        col for col in df.columns
        if col != "Date"
    ]

    for date in duplicate_dates:
        group = df[df["Date"] == date]

        # Compare all fields after trimming surrounding whitespace.
        normalized = group[compare_columns].fillna("").apply(
            lambda column: column.astype(str).str.strip()
        )

        unique_rows = normalized.drop_duplicates()

        results.append({
            "company": path.parent.name,
            "file": path.name,
            "date": date.strftime("%Y-%m-%d"),
            "copies": len(group),
            "distinct_full_records": len(unique_rows),
            "identical_all_fields": len(unique_rows) == 1,
        })

if not results:
    raise RuntimeError("No duplicate dates found for verification.")

report = pd.DataFrame(results)
report.to_csv(REPORT, index=False)

print("FULL-FIELD DUPLICATE VERIFICATION")
print(f"Duplicate date groups: {len(report)}")
print(
    "Groups identical across all fields:",
    int(report["identical_all_fields"].sum()),
)
print(
    "Groups with conflicting fields:",
    int((~report["identical_all_fields"]).sum()),
)
print(f"Report saved: {REPORT}")
