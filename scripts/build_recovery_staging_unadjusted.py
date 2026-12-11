from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CLEANED = ROOT / "data" / "processed" / "nifty50_cleaned.csv"
RECOVERED = ROOT / "data" / "raw" / "nse_bhavcopy" / "missing_constituents_2010_2013_raw.csv"
OUT_DIR = ROOT / "data" / "processed" / "recovery_staging_unadjusted"

BASE_COLUMNS = [
    "Date", "Symbol", "Series", "Prev Close", "Open", "High", "Low",
    "Last", "Close", "VWAP", "Volume", "Turnover", "Trades",
    "Deliverable Volume", "%Deliverble"
]
TARGETS = {
    "ACC", "AMBUJACEM", "BANKBARODA", "BHEL", "CAIRN", "DLF", "IDFC",
    "JINDALSTEL", "JPASSOCIAT", "LUPIN", "NMDC", "PNB", "RANBAXY", "TATAPOWER"
}
TURNOVER_LAKH_TO_RUPEES = 100_000

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    cleaned = pd.read_csv(CLEANED, low_memory=False)
    recovered = pd.read_csv(RECOVERED, low_memory=False)

    # Normalize the existing dataset without changing its values.
    cleaned["Date"] = pd.to_datetime(cleaned["Date"], errors="coerce")
    cleaned["Symbol"] = cleaned["Symbol"].astype(str).str.strip().str.upper()
    cleaned["Series"] = cleaned["Series"].astype(str).str.strip().str.upper()
    missing_base = [c for c in BASE_COLUMNS if c not in cleaned.columns]
    if missing_base:
        raise ValueError(f"Cleaned dataset missing expected columns: {missing_base}")
    cleaned = cleaned[BASE_COLUMNS].copy()

    # Strictly validate the recovered date fields before mapping.
    d1 = pd.to_datetime(recovered["SOURCE_DATE"], format="%Y-%m-%d", errors="coerce")
    d2 = pd.to_datetime(recovered["TIMESTAMP_PARSED"], format="%Y-%m-%d", errors="coerce")
    d3 = pd.to_datetime(recovered["TIMESTAMP"], format="%d-%b-%Y", errors="coerce")
    if d1.isna().any() or d2.isna().any() or d3.isna().any():
        raise ValueError("Recovered data contains invalid date values.")
    if not ((d1 == d2) & (d1 == d3)).all():
        raise ValueError("Recovered date fields do not agree.")
    if recovered["SERIES"].astype(str).str.strip().str.upper().ne("EQ").any():
        raise ValueError("Recovered file contains non-EQ series; refusing to stage.")

    recovered["SYMBOL"] = recovered["SYMBOL"].astype(str).str.strip().str.upper()
    symbols = set(recovered["SYMBOL"].unique())
    if symbols != TARGETS:
        raise ValueError(f"Recovered symbol set differs from expected. Found: {sorted(symbols)}")

    numeric_map = {
        "Prev Close": "PREVCLOSE",
        "Open": "OPEN",
        "High": "HIGH",
        "Low": "LOW",
        "Last": "LAST",
        "Close": "CLOSE",
        "Volume": "TOTTRDQTY",
        "Trades": "TOTALTRADES",
    }
    for dst, src in numeric_map.items():
        recovered[src] = pd.to_numeric(recovered[src], errors="coerce")

    recovered["Date"] = d1
    recovered["Symbol"] = recovered["SYMBOL"]
    recovered["Series"] = recovered["SERIES"].astype(str).str.strip().str.upper()
    recovered["Turnover"] = pd.to_numeric(recovered["TOTTRDVAL"], errors="coerce") * TURNOVER_LAKH_TO_RUPEES
    recovered["VWAP"] = np.where(
        recovered["TOTTRDQTY"].gt(0),
        recovered["Turnover"] / recovered["TOTTRDQTY"],
        np.nan
    )
    recovered["Deliverable Volume"] = np.nan
    recovered["%Deliverble"] = np.nan

    for dst, src in numeric_map.items():
        recovered[dst] = recovered[src]

    staged = recovered[BASE_COLUMNS].copy()
    staged = staged.sort_values(["Date", "Symbol"]).reset_index(drop=True)

    if staged.duplicated(["Date", "Symbol"]).any():
        raise ValueError("Duplicate Date+Symbol rows in recovered staging data.")
    if staged[BASE_COLUMNS[:9]].isna().any().any():
        raise ValueError("Missing required date/symbol/price fields in recovered staging data.")
    if (staged[["Open", "High", "Low", "Close", "Prev Close"]] <= 0).any().any():
        raise ValueError("Non-positive price detected; refusing to stage.")

    overlap = cleaned.merge(staged[["Date", "Symbol"]], on=["Date", "Symbol"], how="inner")
    if not overlap.empty:
        raise ValueError(f"Found {len(overlap)} Date+Symbol overlaps with cleaned data.")

    combined = pd.concat([cleaned, staged], ignore_index=True)
    combined = combined.sort_values(["Date", "Symbol"]).reset_index(drop=True)
    if combined.duplicated(["Date", "Symbol"]).any():
        raise ValueError("Combined dataset contains duplicate Date+Symbol keys.")

    # Preserve fields not present in the standard cleaned schema as provenance.
    provenance_cols = [
        "SOURCE_DATE", "TIMESTAMP", "TIMESTAMP_PARSED", "SOURCE_ARCHIVE",
        "ISIN", "TOTALTRADES", "Unnamed: 11", "Unnamed: 13"
    ]
    provenance = recovered[["Date", "SYMBOL"] + [c for c in provenance_cols if c in recovered.columns]].copy()
    provenance = provenance.rename(columns={"SYMBOL": "Symbol"})

    staged.to_csv(OUT_DIR / "recovered_constituents_unadjusted.csv", index=False, date_format="%Y-%m-%d")
    combined.to_csv(OUT_DIR / "nifty50_cleaned_plus_recovered_unadjusted.csv", index=False, date_format="%Y-%m-%d")
    provenance.to_csv(OUT_DIR / "recovered_constituents_provenance.csv", index=False, date_format="%Y-%m-%d")

    # Compact integrity report.
    lines = [
        "UNADJUSTED RECOVERY STAGING BUILD — COMPLETE",
        "No original project files were modified.",
        f"Existing cleaned rows: {len(cleaned):,}",
        f"Recovered rows staged: {len(staged):,}",
        f"Combined rows: {len(combined):,}",
        f"Recovered symbols: {staged['Symbol'].nunique()}",
        f"Recovered dates: {staged['Date'].nunique()}",
        f"Recovered date range: {staged['Date'].min().date()} to {staged['Date'].max().date()}",
        f"Date+Symbol overlaps with cleaned: {len(overlap):,}",
        f"Combined duplicate Date+Symbol rows: {int(combined.duplicated(['Date','Symbol']).sum()):,}",
        f"Recovered missing Trades: {int(staged['Trades'].isna().sum()):,}",
        f"Recovered missing Deliverable Volume: {int(staged['Deliverable Volume'].isna().sum()):,}",
        f"Recovered missing %Deliverble: {int(staged['%Deliverble'].isna().sum()):,}",
        f"Turnover conversion: TOTTRDVAL x {TURNOVER_LAKH_TO_RUPEES:,} (rupees)",
        "Corporate-action adjustments applied: NO",
        "Production datasets modified: NO",
        "",
        "OUTPUT FILES:",
        str(OUT_DIR / "recovered_constituents_unadjusted.csv"),
        str(OUT_DIR / "nifty50_cleaned_plus_recovered_unadjusted.csv"),
        str(OUT_DIR / "recovered_constituents_provenance.csv"),
        "",
        "IMPORTANT: This is an unadjusted staging build only. Do not use it for return calculations.",
        "Split/bonus adjustments and point-in-time index membership validation remain outstanding."
    ]
    report = "\n".join(lines)
    (OUT_DIR / "staging_build_report.txt").write_text(report, encoding="utf-8")
    print(report)

if __name__ == "__main__":
    main()
