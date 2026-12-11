from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FILE = ROOT / "data" / "raw" / "nse_bhavcopy" / "missing_constituents_2010_2013_raw.csv"

df = pd.read_csv(FILE, dtype=str, low_memory=False)
print("=" * 88)
print("READ-ONLY DATE FIELD DIAGNOSTIC")
print("No files will be changed.")
print("Shape:", df.shape)
print("Columns:", list(df.columns))

for col in ["TIMESTAMP", "SOURCE_DATE", "TIMESTAMP_PARSED", "SOURCE_ARCHIVE"]:
    if col not in df.columns:
        continue
    s = df[col]
    print("\n" + "-" * 88)
    print(col)
    print("Non-null:", int(s.notna().sum()), "Null:", int(s.isna().sum()))
    print("First 25 raw values:")
    print(s.head(25).to_string(index=False))
    print("Last 10 raw values:")
    print(s.tail(10).to_string(index=False))
    print("Sample unique values:")
    print(s.dropna().drop_duplicates().head(20).to_string(index=False))

print("\n" + "=" * 88)
print("DATE PARSING COMPARISON")
for col in ["TIMESTAMP", "SOURCE_DATE", "TIMESTAMP_PARSED"]:
    if col not in df.columns:
        continue
    raw = df[col]
    print(f"\n{col}")
    for dayfirst in [False, True]:
        parsed = pd.to_datetime(raw, errors="coerce", dayfirst=dayfirst)
        valid = parsed.dropna()
        print(
            f"dayfirst={dayfirst}: valid={len(valid):,}/{len(raw):,}; "
            f"unique={valid.nunique():,}; "
            f"range={valid.min() if len(valid) else None} to {valid.max() if len(valid) else None}"
        )
        print("First parsed dates:", valid.head(8).astype(str).tolist())

print("\n" + "=" * 88)
print("SAMPLE BHEL RAW DATE FIELDS")
if "SYMBOL" in df.columns:
    bhel = df.loc[df["SYMBOL"].astype(str).str.upper().eq("BHEL")]
    cols = [c for c in ["SYMBOL", "TIMESTAMP", "SOURCE_DATE", "TIMESTAMP_PARSED", "SOURCE_ARCHIVE", "CLOSE", "PREVCLOSE", "ISIN"] if c in df.columns]
    print(bhel[cols].head(20).to_string(index=False))

print("\nDiagnostic complete. No files modified.")
