from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CLEANED = ROOT / "data" / "processed" / "nifty50_cleaned.csv"
RECOVERED = ROOT / "data" / "raw" / "nse_bhavcopy" / "missing_constituents_2010_2013_raw.csv"
OUT_DIR = ROOT / "data" / "processed" / "recovery_staging_turnover_corrected"

TARGETS = {
    "ACC", "AMBUJACEM", "BANKBARODA", "BHEL", "CAIRN", "DLF", "IDFC",
    "JINDALSTEL", "JPASSOCIAT", "LUPIN", "NMDC", "PNB", "RANBAXY", "TATAPOWER"
}
TURNOVER_CORRECTION_FACTOR = 100_000

BASE_COLUMNS = [
    "Date", "Symbol", "Series", "Prev Close", "Open", "High", "Low",
    "Last", "Close", "VWAP", "Volume", "Turnover", "Trades",
    "Deliverable Volume", "%Deliverble"
]

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    clean = pd.read_csv(CLEANED, low_memory=False)
    clean.columns = [str(c).strip() for c in clean.columns]
    required = set(BASE_COLUMNS)
    missing = sorted(required - set(clean.columns))
    if missing:
        raise ValueError(f"Cleaned source missing required columns: {missing}")

    clean["Date"] = pd.to_datetime(clean["Date"], errors="coerce")
    clean["Symbol"] = clean["Symbol"].astype(str).str.strip().str.upper()
    clean["Series"] = clean["Series"].astype(str).str.strip().str.upper()
    for c in ["VWAP", "Volume", "Turnover"]:
        clean[c] = pd.to_numeric(clean[c], errors="coerce")

    # Correct only the derived staging copy. Original source remains untouched.
    clean_corrected = clean[BASE_COLUMNS].copy()
    clean_corrected["Turnover"] = clean["Turnover"] / TURNOVER_CORRECTION_FACTOR

    rec = pd.read_csv(RECOVERED, low_memory=False)
    d_source = pd.to_datetime(rec["SOURCE_DATE"], format="%Y-%m-%d", errors="coerce")
    d_parsed = pd.to_datetime(rec["TIMESTAMP_PARSED"], format="%Y-%m-%d", errors="coerce")
    d_nse = pd.to_datetime(rec["TIMESTAMP"], format="%d-%b-%Y", errors="coerce")
    if d_source.isna().any() or d_parsed.isna().any() or d_nse.isna().any():
        raise ValueError("Recovered source contains invalid date fields.")
    if not ((d_source == d_parsed) & (d_source == d_nse)).all():
        raise ValueError("Recovered date fields disagree.")
    rec["SYMBOL"] = rec["SYMBOL"].astype(str).str.strip().str.upper()
    rec["SERIES"] = rec["SERIES"].astype(str).str.strip().str.upper()
    if set(rec["SYMBOL"].unique()) != TARGETS:
        raise ValueError("Recovered symbol set does not match expected 14 symbols.")
    if not rec["SERIES"].eq("EQ").all():
        raise ValueError("Recovered rows include non-EQ series.")

    num_map = {
        "Prev Close": "PREVCLOSE",
        "Open": "OPEN",
        "High": "HIGH",
        "Low": "LOW",
        "Last": "LAST",
        "Close": "CLOSE",
        "Volume": "TOTTRDQTY",
        "Trades": "TOTALTRADES",
    }
    for dst, src in num_map.items():
        rec[src] = pd.to_numeric(rec[src], errors="coerce")

    rec["Date"] = d_source
    rec["Symbol"] = rec["SYMBOL"]
    rec["Series"] = rec["SERIES"]
    # Map source quantity before using it to calculate VWAP.
    for dst, src in num_map.items():
        rec[dst] = rec[src]

    rec["Turnover"] = pd.to_numeric(rec["TOTTRDVAL"], errors="coerce")
    rec["VWAP"] = np.where(
        rec["Volume"] > 0,
        rec["Turnover"] / rec["Volume"],
        np.nan
    )
    rec["Deliverable Volume"] = np.nan
    rec["%Deliverble"] = np.nan

    recovered_corrected = rec[BASE_COLUMNS].copy()

    # Ensure no key overlap before concatenation.
    keys_clean = clean_corrected[["Date", "Symbol"]]
    keys_rec = recovered_corrected[["Date", "Symbol"]]
    overlap = keys_clean.merge(keys_rec, on=["Date", "Symbol"], how="inner")
    if not overlap.empty:
        raise ValueError(f"Found {len(overlap)} Date+Symbol overlaps.")

    combined = pd.concat([clean_corrected, recovered_corrected], ignore_index=True)
    combined = combined.sort_values(["Date", "Symbol"]).reset_index(drop=True)
    duplicate_count = int(combined.duplicated(["Date", "Symbol"]).sum())
    if duplicate_count:
        raise ValueError(f"Combined data has {duplicate_count} duplicate Date+Symbol keys.")

    # Verify corrected turnover against VWAP x Volume where all fields exist.
    def identity_audit(df, label):
        valid = (
            df["Turnover"].notna() & df["VWAP"].notna() & df["Volume"].notna()
            & (df["Turnover"] > 0) & (df["VWAP"] > 0) & (df["Volume"] > 0)
        )
        x = df.loc[valid, ["Turnover", "VWAP", "Volume"]].copy()
        if x.empty:
            return {
                "label": label, "n": 0, "median_ratio": np.nan,
                "p95_abs_rel_error": np.nan, "within_1pct": 0
            }
        expected = x["VWAP"] * x["Volume"]
        ratio = x["Turnover"] / expected
        rel_error = (x["Turnover"] - expected).abs() / expected
        return {
            "label": label,
            "n": len(x),
            "median_ratio": float(ratio.median()),
            "p95_abs_rel_error": float(rel_error.quantile(0.95)),
            "within_1pct": int((rel_error <= 0.01).sum())
        }

    audits = [
        identity_audit(clean_corrected, "Corrected original cleaned rows"),
        identity_audit(recovered_corrected, "Recovered rows"),
        identity_audit(combined, "Combined staging dataset")
    ]

    # The source clean data has rounded VWAP, so use a 1% broad validation threshold.
    for a in audits:
        if a["n"] == 0 or a["median_ratio"] < 0.99 or a["median_ratio"] > 1.01:
            raise ValueError(f"Turnover identity audit failed: {a}")
        if a["within_1pct"] < a["n"] * 0.99:
            raise ValueError(f"More than 1% of rows fail the turnover identity tolerance: {a}")

    provenance_cols = [
        "SOURCE_DATE", "TIMESTAMP", "TIMESTAMP_PARSED", "SOURCE_ARCHIVE",
        "ISIN", "TOTALTRADES", "Unnamed: 11", "Unnamed: 13"
    ]
    provenance = rec[["Date", "SYMBOL"] + [c for c in provenance_cols if c in rec.columns]].copy()
    provenance = provenance.rename(columns={"SYMBOL": "Symbol"})

    clean_corrected.to_csv(OUT_DIR / "nifty50_cleaned_turnover_corrected.csv", index=False, date_format="%Y-%m-%d")
    recovered_corrected.to_csv(OUT_DIR / "recovered_constituents_turnover_corrected.csv", index=False, date_format="%Y-%m-%d")
    combined.to_csv(OUT_DIR / "nifty50_plus_recovered_turnover_corrected.csv", index=False, date_format="%Y-%m-%d")
    provenance.to_csv(OUT_DIR / "recovered_constituents_provenance.csv", index=False, date_format="%Y-%m-%d")

    report = [
        "TURNOVER-CORRECTED STAGING BUILD — COMPLETE",
        "Original source files were read only and not modified.",
        f"Original cleaned rows: {len(clean_corrected):,}",
        f"Recovered rows: {len(recovered_corrected):,}",
        f"Combined rows: {len(combined):,}",
        f"Date+Symbol overlaps: {len(overlap):,}",
        f"Combined duplicate Date+Symbol rows: {duplicate_count:,}",
        "",
        "TURNOVER TREATMENT:",
        f"- Original cleaned Turnover divided by {TURNOVER_CORRECTION_FACTOR:,}.",
        "- Recovered Turnover set directly to NSE TOTTRDVAL (no multiplier).",
        "- Recovered VWAP calculated as Turnover / Volume.",
        "- Delivery fields remain missing for recovered rows.",
        "",
        "TURNOVER IDENTITY AUDIT (Turnover / (VWAP x Volume)):",
    ]
    for a in audits:
        report.append(
            f"{a['label']}: n={a['n']:,}; median ratio={a['median_ratio']:.8f}; "
            f"95th percentile relative error={a['p95_abs_rel_error']:.6%}; "
            f"within 1%={a['within_1pct']:,}/{a['n']:,}"
        )
    report += [
        "",
        "CORPORATE-ACTION PRICE ADJUSTMENTS: NOT APPLIED",
        "POINT-IN-TIME INDEX MEMBERSHIP: NOT APPLIED",
        "PRODUCTION DATASETS: NOT MODIFIED",
        "",
        "OUTPUTS:",
        str(OUT_DIR / "nifty50_cleaned_turnover_corrected.csv"),
        str(OUT_DIR / "recovered_constituents_turnover_corrected.csv"),
        str(OUT_DIR / "nifty50_plus_recovered_turnover_corrected.csv"),
        str(OUT_DIR / "recovered_constituents_provenance.csv"),
        "",
        "Do not use this staging dataset for final backtest results until corporate actions, ticker continuity and PIT membership are validated."
    ]
    text = "\n".join(report)
    (OUT_DIR / "turnover_corrected_staging_report.txt").write_text(text, encoding="utf-8")
    print(text)

if __name__ == "__main__":
    main()
