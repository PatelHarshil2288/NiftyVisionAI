from pathlib import Path
import pandas as pd
import numpy as np
from zipfile import ZipFile
import re

ROOT = Path(__file__).resolve().parents[1]
CLEANED = ROOT / "data" / "processed" / "nifty50_cleaned.csv"
ARCHIVES = ROOT / "data" / "raw" / "nse_bhavcopy"
OUT = ROOT / "turnover_unit_reconciliation.txt"

def archive_date(path):
    m = re.search(r"cm(\d{2}[A-Z]{3}\d{4})bhav\.csv\.zip$", path.name, re.I)
    return pd.to_datetime(m.group(1).upper(), format="%d%b%Y", errors="coerce") if m else pd.NaT

def main():
    clean = pd.read_csv(CLEANED, low_memory=False)
    clean["Date"] = pd.to_datetime(clean["Date"], errors="coerce")
    clean["Symbol"] = clean["Symbol"].astype(str).str.strip().str.upper()
    for c in ["Volume", "Turnover", "VWAP"]:
        clean[c] = pd.to_numeric(clean[c], errors="coerce")
    clean = clean.drop_duplicates(["Date", "Symbol"]).set_index(["Date", "Symbol"])

    rows = []
    failures = []
    for path in ARCHIVES.rglob("*.zip"):
        dt = archive_date(path)
        if pd.isna(dt) or dt not in clean.index.get_level_values(0):
            continue
        try:
            with ZipFile(path) as zf:
                csvs = [n for n in zf.namelist() if n.lower().endswith(".csv")]
                if not csvs:
                    continue
                with zf.open(csvs[0]) as f:
                    bh = pd.read_csv(f, low_memory=False)
            bh.columns = [str(c).strip().upper() for c in bh.columns]
            bh["SYMBOL"] = bh["SYMBOL"].astype(str).str.strip().str.upper()
            bh["SERIES"] = bh["SERIES"].astype(str).str.strip().str.upper()
            bh = bh[bh["SERIES"].eq("EQ")].copy()
            for c in ["TOTTRDVAL", "TOTTRDQTY", "CLOSE", "PREVCLOSE"]:
                bh[c] = pd.to_numeric(bh[c], errors="coerce")
            bh["Date"] = dt
            bh = bh.drop_duplicates(["Date", "SYMBOL"])
            for r in bh.itertuples(index=False):
                key = (dt, r.SYMBOL)
                if key not in clean.index:
                    continue
                c = clean.loc[key]
                q = float(r.TOTTRDQTY) if pd.notna(r.TOTTRDQTY) else np.nan
                val = float(r.TOTTRDVAL) if pd.notna(r.TOTTRDVAL) else np.nan
                vwap = float(c["VWAP"]) if pd.notna(c["VWAP"]) else np.nan
                vol = float(c["Volume"]) if pd.notna(c["Volume"]) else np.nan
                turn = float(c["Turnover"]) if pd.notna(c["Turnover"]) else np.nan
                if q > 0 and np.isfinite(val) and np.isfinite(vwap) and np.isfinite(turn):
                    rows.append((dt, r.SYMBOL, val, q, vwap, turn, float(r.CLOSE)))
        except Exception as e:
            failures.append((path.name, str(e)))

    x = pd.DataFrame(rows, columns=["Date","Symbol","TOTTRDVAL","QTY","Clean_VWAP","Clean_Turnover","Bhav_Close"])
    if x.empty:
        raise RuntimeError("No matching rows were available for unit reconciliation.")

    # For each candidate multiplier, compare value/quantity to the cleaned VWAP.
    candidates = [1, 10, 100, 1000, 10000, 100000]
    lines = []
    def p(s=""): lines.append(str(s))
    p("="*100)
    p("READ-ONLY TURNOVER UNIT RECONCILIATION")
    p("Uses VWAP x quantity identity; does not modify any data.")
    p("="*100)
    p(f"Matched observations with value, quantity and VWAP: {len(x):,}")
    p()
    p("CANDIDATE TOTTRDVAL MULTIPLIERS TO RECONSTRUCT RUPEE TURNOVER")
    for m in candidates:
        implied_vwap = (x["TOTTRDVAL"] * m) / x["QTY"]
        err = (implied_vwap - x["Clean_VWAP"]).abs()
        rel = err / x["Clean_VWAP"].abs().clip(lower=1e-9)
        p(f"multiplier={m:>6,}: median_abs_VWAP_error={err.median():.8f}; "
          f"median_relative_error={rel.median():.8%}; within_0.02={int((err<=0.02).sum()):,}/{len(x):,}")
    p()
    ratio_existing = x["Clean_Turnover"] / (x["Clean_VWAP"] * x["QTY"])
    ratio_raw = x["Clean_Turnover"] / x["TOTTRDVAL"]
    p("EXISTING CLEANED TURNOVER SCALE")
    p(f"median Clean_Turnover / (Clean_VWAP x Quantity): {ratio_existing.median():,.6f}")
    p(f"median Clean_Turnover / raw TOTTRDVAL: {ratio_raw.median():,.6f}")
    p()
    p("SAMPLE ROWS")
    p(x.head(12).to_string(index=False))
    p()
    p("DATA COVERAGE")
    p(f"Date range: {x['Date'].min().date()} to {x['Date'].max().date()}")
    p(f"Symbols: {x['Symbol'].nunique()}")
    p(f"Archive read failures: {len(failures)}")
    p()
    p("INTERPRETATION")
    p("- The correct rupee multiplier must make TOTTRDVAL x multiplier / quantity agree with VWAP.")
    p("- A match to the existing cleaned Turnover column alone is not sufficient evidence of correct units.")
    p("- If the inferred multiplier differs from the current builder's 100,000, the staging turnover must be corrected before any downstream use.")
    p("- This script is read-only.")
    p("="*100)
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nReport saved: {OUT}")

if __name__ == "__main__":
    main()
