from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CLEANED = ROOT / "data" / "processed" / "nifty50_cleaned.csv"
ADJUSTED = ROOT / "data" / "processed" / "nifty50_adjusted_prices.csv"
EVENTS = ROOT / "data" / "processed" / "corporate_action_events.csv"
EVENT_AUDIT = ROOT / "data" / "processed" / "corporate_action_adjustment_audit.csv"
STAGING = ROOT / "data" / "processed" / "recovery_staging_turnover_corrected" / "nifty50_plus_recovered_turnover_corrected.csv"
OUT = ROOT / "adjusted_base_readiness_audit.txt"

KEYS = ["Date", "Symbol"]
PRICE_COLS = ["Prev Close", "Open", "High", "Low", "Last", "Close", "VWAP"]
REQUIRED = KEYS + ["Series", "Volume", "Turnover"]

def load(path, name):
    if not path.exists():
        raise FileNotFoundError(f"{name} not found: {path}")
    df = pd.read_csv(path, low_memory=False)
    df.columns = [str(c).strip() for c in df.columns]
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"{name} missing required columns: {missing}")
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["Symbol"] = df["Symbol"].astype(str).str.strip().str.upper()
    df["Series"] = df["Series"].astype(str).str.strip().str.upper()
    for c in PRICE_COLS + ["Volume", "Turnover"]:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df

def main():
    cleaned = load(CLEANED, "Cleaned")
    adjusted = load(ADJUSTED, "Adjusted")
    staging = load(STAGING, "Corrected staging")
    events = pd.read_csv(EVENTS, low_memory=False)
    audit = pd.read_csv(EVENT_AUDIT, low_memory=False)

    lines = []
    def p(s=""): lines.append(str(s))

    p("="*100)
    p("READ-ONLY ADJUSTED BASE READINESS AUDIT")
    p("No files will be modified.")
    p("="*100)
    for name, df in [("Cleaned", cleaned), ("Adjusted", adjusted), ("Corrected staging", staging)]:
        p(f"{name}: rows={len(df):,}; symbols={df['Symbol'].nunique()}; "
          f"dates={df['Date'].nunique()}; range={df['Date'].min().date()} to {df['Date'].max().date()}; "
          f"invalid dates={int(df['Date'].isna().sum())}; duplicate Date+Symbol={int(df.duplicated(KEYS).sum())}")
    p()

    ck = cleaned[KEYS].drop_duplicates()
    ak = adjusted[KEYS].drop_duplicates()
    missing_in_adjusted = ck.merge(ak, on=KEYS, how="left", indicator=True).query("_merge=='left_only'")
    extra_in_adjusted = ak.merge(ck, on=KEYS, how="left", indicator=True).query("_merge=='left_only'")
    p("CLEANED VS ADJUSTED KEY RECONCILIATION")
    p(f"Keys in cleaned but missing adjusted: {len(missing_in_adjusted):,}")
    p(f"Keys in adjusted but absent cleaned: {len(extra_in_adjusted):,}")
    p()

    common = cleaned.merge(adjusted, on=KEYS, how="inner", suffixes=("_clean", "_adj"))
    p(f"Matched Date+Symbol rows: {len(common):,}")
    for col in PRICE_COLS:
        a, b = f"{col}_clean", f"{col}_adj"
        if a not in common or b not in common:
            continue
        x = pd.to_numeric(common[a], errors="coerce")
        y = pd.to_numeric(common[b], errors="coerce")
        valid = x.notna() & y.notna()
        changed = valid & ((x-y).abs() > 1e-8)
        p(f"{col:12s}: comparable={int(valid.sum()):,}; changed by adjustment={int(changed.sum()):,}; unchanged={int((valid & ~changed).sum()):,}")
    p()

    # Turnover scaling audit on adjusted base, compared to VWAP*Volume.
    p("ADJUSTED DATA TURNOVER IDENTITY")
    valid = (
        adjusted["Turnover"].gt(0) & adjusted["VWAP"].gt(0) & adjusted["Volume"].gt(0) &
        adjusted["Turnover"].notna() & adjusted["VWAP"].notna() & adjusted["Volume"].notna()
    )
    ratios = adjusted.loc[valid, "Turnover"] / (
        adjusted.loc[valid, "VWAP"] * adjusted.loc[valid, "Volume"]
    )
    p(f"Valid rows={len(ratios):,}; median Turnover/(VWAP*Volume)={ratios.median():,.8f}; "
      f"within 1% of 1={int(ratios.between(.99,1.01).sum()):,}/{len(ratios):,}")
    p()

    p("CORPORATE ACTION REGISTERS")
    p(f"Event register rows={len(events):,}; columns={list(events.columns)}")
    p(f"Adjustment audit rows={len(audit):,}; columns={list(audit.columns)}")
    if "Verification" in events:
        p("Event verification values:")
        p(events["Verification"].fillna("<blank>").value_counts(dropna=False).to_string())
    if "Status" in audit:
        p("Audit status values:")
        p(audit["Status"].fillna("<blank>").value_counts(dropna=False).to_string())
    p()

    p("RECOVERED SYMBOL PRESENCE IN ADJUSTED BASE")
    rec_symbols = sorted(set(staging["Symbol"]) - set(cleaned["Symbol"]))
    for sym in rec_symbols:
        p(f"{sym}: in adjusted base={sym in set(adjusted['Symbol'])}")
    p()

    p("READINESS NOTES")
    p("- Adjusted prices are the appropriate base for further price-action integration only if key reconciliation passes.")
    p("- This audit does not assume the event register is complete or that every event is independently verified.")
    p("- Turnover in adjusted output must be corrected separately if its scale remains 100,000x.")
    p("- Recovered 14 securities are absent from original cleaned data by design; they require separate staging integration.")
    p("- No original or staging files are modified.")
    p("="*100)

    OUT.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nReport saved: {OUT}")

if __name__ == "__main__":
    main()
