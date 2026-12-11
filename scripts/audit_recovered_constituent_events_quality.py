from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RECOVERED = ROOT / "data" / "raw" / "nse_bhavcopy" / "missing_constituents_2010_2013_raw.csv"
EVENTS = ROOT / "data" / "processed" / "corporate_action_events.csv"
OUT = ROOT / "recovered_constituent_event_and_quality_audit.txt"

TARGETS = [
    "ACC", "AMBUJACEM", "BANKBARODA", "BHEL", "CAIRN", "DLF", "IDFC",
    "JINDALSTEL", "JPASSOCIAT", "LUPIN", "NMDC", "PNB", "RANBAXY", "TATAPOWER"
]

def main():
    recovered = pd.read_csv(RECOVERED, low_memory=False)
    events = pd.read_csv(EVENTS, low_memory=False)

    recovered["SYMBOL"] = recovered["SYMBOL"].astype(str).str.strip().str.upper()
    recovered["DATE"] = pd.to_datetime(recovered["SOURCE_DATE"], format="%Y-%m-%d", errors="coerce")
    for col in ["OPEN", "HIGH", "LOW", "CLOSE", "LAST", "PREVCLOSE", "TOTTRDQTY", "TOTTRDVAL", "TOTALTRADES"]:
        recovered[col] = pd.to_numeric(recovered[col], errors="coerce")
    recovered["ISIN"] = recovered["ISIN"].fillna("").astype(str).str.strip()

    events["Symbol"] = events["Symbol"].astype(str).str.strip().str.upper()
    events["Date"] = pd.to_datetime(events["Date"], errors="coerce")
    events["Factor"] = pd.to_numeric(events["Factor"], errors="coerce")

    lines = []
    def p(s=""):
        lines.append(str(s))

    p("=" * 100)
    p("READ-ONLY RECOVERED CONSTITUENT EVENT + DATA QUALITY AUDIT")
    p("No files will be modified.")
    p("=" * 100)
    p(f"Recovered rows: {len(recovered):,}; symbols: {recovered['SYMBOL'].nunique()}; dates: {recovered['DATE'].nunique()}")
    p(f"Corporate-action register rows: {len(events):,}")
    p()

    p("=" * 100)
    p("1. EXISTING REGISTER EVENTS MATCHING RECOVERED SYMBOLS")
    p("=" * 100)
    matched = events[events["Symbol"].isin(TARGETS)].sort_values(["Symbol", "Date"])
    if matched.empty:
        p("No exact-symbol matches in the current event register.")
    else:
        p(matched.to_string(index=False))
    p()
    p("Per-symbol event count:")
    counts = matched.groupby("Symbol").size().to_dict()
    for symbol in TARGETS:
        p(f"{symbol:12s} {counts.get(symbol, 0):3d}")
    p()

    p("=" * 100)
    p("2. PRICE / OHLC / VOLUME QUALITY")
    p("=" * 100)
    price_cols = ["OPEN", "HIGH", "LOW", "CLOSE", "LAST", "PREVCLOSE"]
    p("Missing counts:")
    for col in price_cols + ["TOTTRDQTY", "TOTALTRADES", "ISIN"]:
        if col == "ISIN":
            missing = recovered[col].eq("").sum()
        else:
            missing = recovered[col].isna().sum()
        p(f"{col:12s}: {missing:,}")
    invalid_price = recovered[price_cols].le(0).any(axis=1)
    bad_ohlc = (
        (recovered["HIGH"] < recovered[["OPEN", "LOW", "CLOSE"]].max(axis=1)) |
        (recovered["LOW"] > recovered[["OPEN", "HIGH", "CLOSE"]].min(axis=1))
    )
    p(f"Rows with non-positive price fields: {int(invalid_price.sum()):,}")
    p(f"Rows failing basic OHLC bounds: {int(bad_ohlc.sum()):,}")
    p(f"Rows with negative traded quantity: {int(recovered['TOTTRDQTY'].lt(0).sum()):,}")
    p(f"Rows with negative trade count: {int(recovered['TOTALTRADES'].lt(0).sum()):,}")
    p()

    p("=" * 100)
    p("3. ISIN CHANGES AND MISSING ISIN BY SYMBOL")
    p("=" * 100)
    for symbol in TARGETS:
        part = recovered[recovered["SYMBOL"] == symbol].sort_values("DATE")
        known = part.loc[part["ISIN"].ne(""), ["DATE", "ISIN"]].drop_duplicates()
        isin_counts = part["ISIN"].replace("", pd.NA).dropna().value_counts().to_dict()
        p(f"\n{symbol}: missing ISIN rows={int(part['ISIN'].eq('').sum()):,}; known ISINs={isin_counts}")
        if len(known):
            changes = known[known["ISIN"].ne(known["ISIN"].shift())]
            for row in changes.itertuples(index=False):
                p(f"  {row.DATE.date()}  {row.ISIN}")
        else:
            p("  No ISIN values available.")
    p()

    p("=" * 100)
    p("4. DAILY PRICE DISCONTINUITY SCREEN")
    p("=" * 100)
    p("Screening rule: absolute close-to-prev-close ratio >= 1.8 or <= 0.55.")
    p("This is a review flag only; it does not prove a corporate action.")
    recovered = recovered.sort_values(["SYMBOL", "DATE"]).copy()
    ratio = recovered["CLOSE"] / recovered["PREVCLOSE"]
    flagged = recovered.loc[(ratio >= 1.8) | (ratio <= 0.55),
                             ["DATE", "SYMBOL", "ISIN", "PREVCLOSE", "OPEN", "HIGH", "LOW", "CLOSE", "TOTTRDQTY"]].copy()
    flagged["CLOSE_PREVCLOSE_RATIO"] = ratio.loc[flagged.index]
    if flagged.empty:
        p("No large one-day discontinuities flagged.")
    else:
        p(flagged.to_string(index=False, max_rows=250))
    p()

    p("=" * 100)
    p("5. RECOVERY READINESS CHECKS")
    p("=" * 100)
    p(f"All expected symbols present: {set(TARGETS) == set(recovered['SYMBOL'].unique())}")
    per_symbol = recovered.groupby("SYMBOL").agg(rows=("DATE", "size"), unique_dates=("DATE", "nunique"))
    p(f"Exactly 1,000 rows and dates per symbol: {bool(((per_symbol['rows'] == 1000) & (per_symbol['unique_dates'] == 1000)).all())}")
    p(f"Duplicate symbol/date rows: {int(recovered.duplicated(['SYMBOL', 'DATE']).sum())}")
    p(f"Invalid dates: {int(recovered['DATE'].isna().sum())}")
    p()
    p("IMPORTANT:")
    p("- An event-register match is a lead, not proof that the event belongs to this historical security series.")
    p("- Large price moves are review flags, not automatic split/bonus events.")
    p("- Do not adjust recovered prices until every material discontinuity and identity transition is reviewed.")
    p("- This script is read-only and writes only its own text report.")
    p("=" * 100)

    OUT.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nReport saved: {OUT}")

if __name__ == "__main__":
    main()
