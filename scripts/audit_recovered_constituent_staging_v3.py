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

def load(path, label):
    print(f"\n{label}: {path}")
    if not path.exists():
        raise SystemExit(f"Missing file: {path}")
    df = pd.read_csv(path, low_memory=False)
    print("Shape:", df.shape)
    print("Columns:", list(df.columns))
    return df

def normalize_recovered(raw):
    rename = {
        "SYMBOL": "Symbol", "SERIES": "Series", "OPEN": "Open",
        "HIGH": "High", "LOW": "Low", "CLOSE": "Close",
        "LAST": "Last", "PREVCLOSE": "Prev Close",
        "TOTTRDQTY": "Volume", "TOTTRDVAL": "Turnover",
        "TOTALTRADES": "Trades",
    }
    df = raw.rename(columns=rename).copy()
    # Explicit format is essential: these two columns are ISO YYYY-MM-DD.
    df["Date_from_SOURCE_DATE"] = pd.to_datetime(
        df["SOURCE_DATE"].astype(str).str.strip(),
        format="%Y-%m-%d", errors="coerce"
    )
    df["Date_from_TIMESTAMP_PARSED"] = pd.to_datetime(
        df["TIMESTAMP_PARSED"].astype(str).str.strip(),
        format="%Y-%m-%d", errors="coerce"
    )
    # Original NSE archive field uses e.g. 4-JAN-2010.
    df["Date_from_TIMESTAMP"] = pd.to_datetime(
        df["TIMESTAMP"].astype(str).str.strip(),
        format="%d-%b-%Y", errors="coerce"
    )
    df["Date"] = df["Date_from_TIMESTAMP_PARSED"]
    df["Symbol"] = df["Symbol"].astype(str).str.strip().str.upper()
    if "Series" in df.columns:
        df["Series"] = df["Series"].astype(str).str.strip().str.upper()
    return df

print("=" * 90)
print("READ-ONLY STAGING AUDIT V3 — STRICT DATE FORMATS")
print("No files will be modified.")
print("=" * 90)

cleaned = load(CLEANED, "EXISTING CLEANED DATA")
raw = load(RECOVERED, "RECOVERED NSE DATA")
events = load(EVENTS, "CORPORATE ACTION REGISTER")

cleaned["Date"] = pd.to_datetime(cleaned["Date"], format="%Y-%m-%d", errors="coerce")
cleaned["Symbol"] = cleaned["Symbol"].astype(str).str.strip().str.upper()
recovered = normalize_recovered(raw)

print("\n" + "=" * 90)
print("DATE FIELD VALIDATION")
for col in ["Date_from_SOURCE_DATE", "Date_from_TIMESTAMP_PARSED", "Date_from_TIMESTAMP"]:
    s = recovered[col]
    print(
        f"{col}: valid={s.notna().sum():,}/{len(s):,}; "
        f"unique={s.nunique():,}; min={s.min()}; max={s.max()}"
    )

all_equal = (
    recovered["Date_from_SOURCE_DATE"].eq(recovered["Date_from_TIMESTAMP_PARSED"])
    & recovered["Date_from_SOURCE_DATE"].eq(recovered["Date_from_TIMESTAMP"])
)
print("Rows where all 3 date fields agree:", int(all_equal.sum()), "/", len(recovered))
if not all_equal.all():
    print("Date disagreement samples:")
    cols = ["Symbol", "TIMESTAMP", "SOURCE_DATE", "TIMESTAMP_PARSED",
            "Date_from_TIMESTAMP", "Date_from_SOURCE_DATE", "Date_from_TIMESTAMP_PARSED"]
    print(recovered.loc[~all_equal, cols].head(25).to_string(index=False))

print("\n" + "=" * 90)
print("DATE COVERAGE")
for label, df in [("cleaned", cleaned), ("recovered", recovered)]:
    print(
        f"{label}: {df['Date'].min().date()} to {df['Date'].max().date()} | "
        f"{df['Date'].nunique():,} unique dates | {df['Symbol'].nunique():,} symbols"
    )

print("\n" + "=" * 90)
print("RECOVERED SYMBOL COVERAGE")
coverage = recovered.groupby("Symbol").agg(
    rows=("Date", "size"), unique_dates=("Date", "nunique"),
    first_date=("Date", "min"), last_date=("Date", "max")
)
for symbol in TARGETS:
    if symbol not in coverage.index:
        print(symbol, "MISSING")
    else:
        r = coverage.loc[symbol]
        print(
            f"{symbol:12s} rows={int(r.rows):4d} dates={int(r.unique_dates):4d} "
            f"from={r.first_date.date()} to={r.last_date.date()}"
        )

print("\n" + "=" * 90)
print("DUPLICATE AND OVERLAP CHECKS")
for label, df in [("cleaned", cleaned), ("recovered", recovered)]:
    valid = df.loc[df["Date"].notna()]
    dup = valid.duplicated(["Date", "Symbol"], keep=False)
    print(
        f"{label}: invalid dates={int(df['Date'].isna().sum()):,}; "
        f"duplicate Date+Symbol rows={int(dup.sum()):,}"
    )
    if dup.any():
        print(valid.loc[dup, ["Date", "Symbol"]].sort_values(["Symbol", "Date"]).head(20).to_string(index=False))

cleaned_keys = set(zip(cleaned.loc[cleaned.Date.notna(), "Date"],
                       cleaned.loc[cleaned.Date.notna(), "Symbol"]))
recovered_keys = set(zip(recovered.loc[recovered.Date.notna(), "Date"],
                         recovered.loc[recovered.Date.notna(), "Symbol"]))
overlap = cleaned_keys & recovered_keys
print("Exact Date+Symbol overlap:", len(overlap))

print("\n" + "=" * 90)
print("BHEL SPLIT WINDOW")
for symbol, start, end in [
    ("BHEL", "2011-09-27", "2011-10-07"),
    ("TATAPOWER", "2011-09-21", "2011-09-30"),
]:
    sub = recovered.loc[
        recovered.Symbol.eq(symbol)
        & recovered.Date.between(pd.Timestamp(start), pd.Timestamp(end))
    ]
    cols = [c for c in [
        "Date", "Symbol", "Series", "ISIN", "Prev Close",
        "Open", "High", "Low", "Close", "Volume", "Trades"
    ] if c in sub.columns]
    print(f"\n{symbol} {start} to {end}: {len(sub)} rows")
    print(sub[cols].sort_values("Date").to_string(index=False) if len(sub) else "NO ROWS")

print("\n" + "=" * 90)
print("EVENT REGISTER")
events["Symbol"] = events["Symbol"].astype(str).str.strip().str.upper()
for symbol in ["BHEL", "TATAPOWER"]:
    rows = events.loc[events.Symbol.eq(symbol)]
    print(f"\n{symbol}:")
    print(rows.to_string(index=False) if len(rows) else "NONE")

print("\nRead-only staging audit v3 complete. No files modified.")
