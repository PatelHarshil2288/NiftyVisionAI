from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CLEANED = ROOT / "data" / "processed" / "nifty50_cleaned.csv"
RAW = ROOT / "data" / "raw" / "NIFTY50_all.csv"
OUT = ROOT / "turnover_full_dataset_audit.txt"

def stats(frame, label):
    x = frame.copy()
    for c in ["Turnover", "VWAP", "Volume"]:
        x[c] = pd.to_numeric(x[c], errors="coerce")
    valid = (
        x["Turnover"].gt(0) & x["VWAP"].gt(0) & x["Volume"].gt(0) &
        x["Turnover"].notna() & x["VWAP"].notna() & x["Volume"].notna()
    )
    x = x.loc[valid].copy()
    x["expected_turnover"] = x["VWAP"] * x["Volume"]
    x["ratio"] = x["Turnover"] / x["expected_turnover"]
    x["year"] = pd.to_datetime(x["Date"], errors="coerce").dt.year
    x["relative_error_if_div_1e5"] = ((x["Turnover"] / 100000) - x["expected_turnover"]).abs() / x["expected_turnover"]
    x["relative_error_as_is"] = (x["Turnover"] - x["expected_turnover"]).abs() / x["expected_turnover"]

    lines = []
    def p(s=""): lines.append(str(s))
    p(f"{label}: valid rows={len(x):,}; symbols={x['Symbol'].nunique()}")
    p(f"Turnover / (VWAP x Volume): median={x['ratio'].median():,.8f}; "
      f"p05={x['ratio'].quantile(.05):,.8f}; p95={x['ratio'].quantile(.95):,.8f}")
    p(f"Rows within 1% of ratio 1: {int((x['ratio'].between(.99, 1.01)).sum()):,} ({(x['ratio'].between(.99,1.01)).mean():.2%})")
    p(f"Rows within 1% of ratio 100,000: {int((x['ratio'].between(99000,101000)).sum()):,} ({(x['ratio'].between(99000,101000)).mean():.2%})")
    p(f"Median relative error using Turnover as-is: {x['relative_error_as_is'].median():.8%}")
    p(f"Median relative error after dividing Turnover by 100,000: {x['relative_error_if_div_1e5'].median():.8%}")
    p()
    p("BY YEAR:")
    year = x.groupby("year").agg(
        rows=("ratio","size"),
        median_ratio=("ratio","median"),
        pct_near_1=("ratio", lambda s: s.between(.99,1.01).mean()*100),
        pct_near_1e5=("ratio", lambda s: s.between(99000,101000).mean()*100)
    )
    p(year.to_string(float_format=lambda v: f"{v:,.4f}"))
    p()
    p("BY SYMBOL (largest deviation from 1e5 scale shown first):")
    sym = x.groupby("Symbol").agg(
        rows=("ratio","size"),
        median_ratio=("ratio","median"),
        pct_near_1e5=("ratio", lambda s: s.between(99000,101000).mean()*100),
        pct_near_1=("ratio", lambda s: s.between(.99,1.01).mean()*100)
    )
    p(sym.to_string(float_format=lambda v: f"{v:,.4f}"))
    return lines

def main():
    cleaned = pd.read_csv(CLEANED, low_memory=False)
    cleaned.columns = [str(c).strip() for c in cleaned.columns]
    cleaned["Symbol"] = cleaned["Symbol"].astype(str).str.strip().str.upper()
    if "Series" in cleaned:
        cleaned = cleaned[cleaned["Series"].astype(str).str.upper().eq("EQ")].copy()

    out = [
        "="*100,
        "READ-ONLY FULL DATASET TURNOVER SCALE AUDIT",
        "No files will be modified.",
        "="*100,
        *stats(cleaned, "CLEANED DATASET"),
        "",
        "CONCLUSION RULE:",
        "- If ratios are consistently near 100,000 across years and symbols, the cleaned Turnover field is scaled by 100,000 relative to VWAP x Volume.",
        "- If ratios vary materially, do not apply a blanket correction; investigate by period/symbol.",
        "- This audit does not modify the cleaned dataset or staging outputs.",
        "="*100
    ]
    text = "\n".join(out)
    OUT.write_text(text, encoding="utf-8")
    print(text)
    print(f"\nReport saved: {OUT}")

if __name__ == "__main__":
    main()
