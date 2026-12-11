from pathlib import Path
from zipfile import ZipFile
import re
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CLEANED = ROOT / "data" / "processed" / "nifty50_cleaned.csv"
ARCHIVE_ROOT = ROOT / "data" / "raw" / "nse_bhavcopy"
OUT = ROOT / "nse_bhavcopy_vs_cleaned_schema_audit.txt"

PRICE_PAIRS = {
    "Open": "OPEN",
    "High": "HIGH",
    "Low": "LOW",
    "Close": "CLOSE",
    "Prev Close": "PREVCLOSE",
    "Last": "LAST",
    "Volume": "TOTTRDQTY",
    "Trades": "TOTALTRADES",
    "Turnover": "TOTTRDVAL",
}

def parse_archive_date(path):
    # Expected: cmDDMMMYYYYbhav.csv.zip
    m = re.search(r"cm(\d{2}[A-Z]{3}\d{4})bhav\.csv\.zip$", path.name, re.I)
    if not m:
        return None
    return pd.to_datetime(m.group(1).upper(), format="%d%b%Y", errors="coerce")

def read_archive(path):
    with ZipFile(path) as zf:
        names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if not names:
            raise ValueError("No CSV member in archive")
        with zf.open(names[0]) as f:
            df = pd.read_csv(f, low_memory=False)
    df.columns = [str(c).strip().upper() for c in df.columns]
    if "SERIES" in df.columns:
        df = df[df["SERIES"].astype(str).str.upper().eq("EQ")].copy()
    df["SYMBOL"] = df["SYMBOL"].astype(str).str.strip().str.upper()
    return df

def main():
    cleaned = pd.read_csv(CLEANED, low_memory=False)
    cleaned.columns = [str(c).strip() for c in cleaned.columns]
    cleaned["Date"] = pd.to_datetime(cleaned["Date"], errors="coerce")
    cleaned["Symbol"] = cleaned["Symbol"].astype(str).str.strip().str.upper()
    if "Series" in cleaned.columns:
        cleaned = cleaned[cleaned["Series"].astype(str).str.upper().eq("EQ")].copy()

    numeric_clean = list(PRICE_PAIRS.keys())
    for c in numeric_clean:
        if c in cleaned.columns:
            cleaned[c] = pd.to_numeric(cleaned[c], errors="coerce")

    archives = []
    for path in ARCHIVE_ROOT.rglob("*.zip"):
        dt = parse_archive_date(path)
        if pd.notna(dt):
            archives.append((dt, path))
    archives.sort(key=lambda x: x[0])

    lines = []
    def p(s=""):
        lines.append(str(s))

    p("=" * 100)
    p("READ-ONLY NSE BHAVCOPY VS CLEANED DATA SCHEMA / UNIT AUDIT")
    p("No project data files will be modified.")
    p("=" * 100)
    p(f"Cleaned data: {CLEANED}")
    p(f"Cleaned rows: {len(cleaned):,}; unique symbols: {cleaned['Symbol'].nunique()}")
    p(f"Archives discovered: {len(archives):,}")
    p()

    compared = {k: [] for k in PRICE_PAIRS}
    matched_rows = 0
    failed_archives = []
    exact_keys = 0
    sample_rows = []

    cleaned_groups = {d: g.set_index("Symbol", drop=False) for d, g in cleaned.groupby("Date")}

    for i, (dt, path) in enumerate(archives, 1):
        try:
            bhav = read_archive(path)
            if dt not in cleaned_groups:
                continue
            cg = cleaned_groups[dt]
            bhav = bhav[bhav["SYMBOL"].isin(cg.index)].copy()
            if bhav.empty:
                continue
            bhav = bhav.drop_duplicates("SYMBOL", keep=False).set_index("SYMBOL")
            common = bhav.index.intersection(cg.index)
            if len(common) == 0:
                continue
            cpart = cg.loc[common]
            bpart = bhav.loc[common]
            matched_rows += len(common)
            exact_keys += len(common)

            for clean_col, bhav_col in PRICE_PAIRS.items():
                if clean_col not in cpart.columns or bhav_col not in bpart.columns:
                    continue
                a = pd.to_numeric(cpart[clean_col], errors="coerce").to_numpy(dtype=float)
                b = pd.to_numeric(bpart[bhav_col], errors="coerce").to_numpy(dtype=float)
                ok = np.isfinite(a) & np.isfinite(b)
                if ok.any():
                    diff = np.abs(a[ok] - b[ok])
                    rel = diff / np.maximum(np.abs(b[ok]), 1e-12)
                    compared[clean_col].append((int(ok.sum()), int((diff <= 1e-6).sum()),
                                                float(np.median(rel)), float(np.max(rel))))
            if len(sample_rows) < 12:
                for sym in list(common[:2]):
                    sample_rows.append((dt.date(), sym,
                                        float(cpart.loc[sym, "Turnover"]) if "Turnover" in cpart else np.nan,
                                        float(bpart.loc[sym, "TOTTRDVAL"]) if "TOTTRDVAL" in bpart else np.nan,
                                        float(cpart.loc[sym, "VWAP"]) if "VWAP" in cpart else np.nan,
                                        float(bpart.loc[sym, "TOTTRDVAL"]) / float(bpart.loc[sym, "TOTTRDQTY"])
                                        if "TOTTRDVAL" in bpart and "TOTTRDQTY" in bpart and float(bpart.loc[sym, "TOTTRDQTY"]) else np.nan))
        except Exception as e:
            failed_archives.append((path.name, str(e)))

    p(f"Matched cleaned-vs-bhavcopy Date+Symbol observations: {matched_rows:,}")
    p(f"Archive read failures: {len(failed_archives):,}")
    p()
    p("FIELD COMPARISON (exact means absolute difference <= 1e-6)")
    for col, records in compared.items():
        if not records:
            p(f"{col:14s}: no comparable observations")
            continue
        n = sum(x[0] for x in records)
        exact = sum(x[1] for x in records)
        med_rel = float(np.median([x[2] for x in records]))
        max_rel = max(x[3] for x in records)
        p(f"{col:14s}: n={n:,}; exact={exact:,} ({exact/n:.2%}); median relative diff={med_rel:.8g}; max relative diff={max_rel:.8g}")
    p()
    p("TURNOVER / VWAP EXAMPLES")
    p("Date        Symbol       Clean_Turnover   NSE_TOTTRDVAL   Clean_VWAP   NSE_value_per_share")
    for row in sample_rows:
        d, sym, ct, nv, cv, nvw = row
        p(f"{d}  {sym:12s} {ct:15,.4f} {nv:15,.4f} {cv:12,.4f} {nvw:20,.6f}")
    p()
    p("FAILED ARCHIVES (first 20)")
    for item in failed_archives[:20]:
        p(f"{item[0]}: {item[1]}")
    p()
    p("INTERPRETATION NOTES")
    p("- This compares the existing cleaned dataset with official NSE EQ bhavcopy rows on matching dates and exact symbols.")
    p("- It is intended to establish column mapping and turnover units before adding recovered rows.")
    p("- VWAP is compared separately to NSE TOTTRDVAL / TOTTRDQTY in the examples.")
    p("- Missing delivery fields in recovered bhavcopies must remain missing; do not fabricate delivery volume or delivery percentage.")
    p("- No source or production dataset is changed.")
    p("=" * 100)

    OUT.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nReport saved: {OUT}")

if __name__ == "__main__":
    main()
