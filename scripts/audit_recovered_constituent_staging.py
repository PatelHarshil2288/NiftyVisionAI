from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CLEANED = ROOT / "data" / "processed" / "nifty50_cleaned.csv"
RECOVERED = ROOT / "data" / "raw" / "nse_bhavcopy" / "missing_constituents_2010_2013_raw.csv"
EVENTS = ROOT / "data" / "processed" / "corporate_action_events.csv"

TARGETS = [
    "ACC", "AMBUJACEM", "BANKBARODA", "BHEL", "CAIRN", "DLF", "IDFC",
    "JINDALSTEL", "JPASSOCIAT", "LUPIN", "NMDC", "PNB", "RANBAXY", "TATAPOWER"
]

def load_csv(path, label):
    print(f"\n{label}: {path}")
    if not path.exists():
        print("MISSING FILE")
        return None
    df = pd.read_csv(path, low_memory=False)
    print("Shape:", df.shape)
    print("Columns:", list(df.columns))
    return df

def standardize(df):
    out = df.copy()
    if "Date" in out.columns:
        out["Date"] = pd.to_datetime(out["Date"], errors="coerce")
    if "Symbol" in out.columns:
        out["Symbol"] = out["Symbol"].astype(str).str.strip().str.upper()
    return out

print("=" * 88)
print("READ-ONLY STAGING INTEGRATION CHECK")
print("No files will be changed.")
print("=" * 88)

cleaned = load_csv(CLEANED, "EXISTING CLEANED DATA")
recovered = load_csv(RECOVERED, "RECOVERED CONSTITUENT DATA")
events = load_csv(EVENTS, "CURRENT CORPORATE ACTION REGISTER")

if cleaned is None or recovered is None:
    raise SystemExit("\nCannot continue: required input file is missing.")

cleaned = standardize(cleaned)
recovered = standardize(recovered)

required = {"Date", "Symbol"}
for label, df in [("cleaned", cleaned), ("recovered", recovered)]:
    missing = required - set(df.columns)
    if missing:
        print(f"\nERROR: {label} data missing required columns: {sorted(missing)}")
        raise SystemExit(1)

print("\n" + "=" * 88)
print("DATE COVERAGE")
for label, df in [("cleaned", cleaned), ("recovered", recovered)]:
    print(
        f"{label}: {df['Date'].min().date()} to {df['Date'].max().date()} | "
        f"{df['Date'].nunique():,} unique dates | {df['Symbol'].nunique():,} symbols"
    )

print("\n" + "=" * 88)
print("RECOVERED SYMBOL COVERAGE")
coverage = recovered.groupby("Symbol").agg(
    rows=("Date", "size"),
    first_date=("Date", "min"),
    last_date=("Date", "max"),
    unique_dates=("Date", "nunique"),
)
for symbol in TARGETS:
    if symbol in coverage.index:
        r = coverage.loc[symbol]
        print(
            f"{symbol:12s} rows={int(r.rows):4d} dates={int(r.unique_dates):4d} "
            f"from={r.first_date.date()} to={r.last_date.date()}"
        )
    else:
        print(f"{symbol:12s} MISSING")

print("\n" + "=" * 88)
print("DUPLICATE AND OVERLAP CHECKS")
for label, df in [("cleaned", cleaned), ("recovered", recovered)]:
    dup = df.duplicated(["Date", "Symbol"], keep=False)
    print(f"{label}: duplicate Date+Symbol rows = {int(dup.sum()):,}")
    if dup.any():
        print(df.loc[dup, ["Date", "Symbol"]].sort_values(["Symbol", "Date"]).head(20).to_string(index=False))

cleaned_keys = set(zip(cleaned["Date"], cleaned["Symbol"]))
recovered_keys = set(zip(recovered["Date"], recovered["Symbol"]))
overlap = cleaned_keys & recovered_keys
print("Exact Date+Symbol overlap between datasets:", len(overlap))
if overlap:
    print("First 30 overlapping keys:")
    print(pd.DataFrame(list(overlap), columns=["Date", "Symbol"]).sort_values(["Symbol", "Date"]).head(30).to_string(index=False))

print("\n" + "=" * 88)
print("COLUMN COMPATIBILITY")
print("Only in cleaned:", sorted(set(cleaned.columns) - set(recovered.columns)))
print("Only in recovered:", sorted(set(recovered.columns) - set(cleaned.columns)))
print("Common columns:", sorted(set(cleaned.columns) & set(recovered.columns)))

print("\n" + "=" * 88)
print("BHEL AND TATAPOWER SPLIT-WINDOW RAW DATA")
for symbol, start, end in [
    ("BHEL", "2011-09-27", "2011-10-07"),
    ("TATAPOWER", "2011-09-21", "2011-09-30"),
]:
    subset = recovered.loc[
        (recovered["Symbol"] == symbol)
        & recovered["Date"].between(pd.Timestamp(start), pd.Timestamp(end))
    ].copy()
    print(f"\n{symbol} ({start} to {end}) rows={len(subset)}")
    cols = [
        c for c in [
            "Date", "Symbol", "Series", "ISIN", "Prev Close",
            "Open", "High", "Low", "Close", "Volume"
        ] if c in subset.columns
    ]
    if len(subset):
        print(subset[cols].sort_values("Date").to_string(index=False))
    else:
        print("NO ROWS FOUND")

print("\n" + "=" * 88)
print("CURRENT EVENT REGISTER CHECK")
if events is not None and {"Date", "Symbol", "Factor"}.issubset(events.columns):
    ev = standardize(events)
    ev["Factor"] = pd.to_numeric(ev["Factor"], errors="coerce")
    for symbol in ["BHEL", "TATAPOWER"]:
        print(f"\n{symbol} existing events:")
        rows = ev.loc[ev["Symbol"] == symbol]
        print(rows.to_string(index=False) if len(rows) else "NONE")
else:
    print("Event file missing expected Date/Symbol/Factor columns.")

print("\nRead-only staging check complete. No files modified.")
