from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CLEANED = ROOT / "data" / "processed" / "nifty50_cleaned.csv"
ADJUSTED = ROOT / "data" / "processed" / "nifty50_adjusted_prices.csv"
EVENTS = ROOT / "data" / "processed" / "corporate_action_events.csv"
AUDIT = ROOT / "data" / "processed" / "corporate_action_adjustment_audit.csv"
ENGINE = ROOT / "src" / "adjust_prices_for_corporate_actions.py"
OUT = ROOT / "adjustment_engine_volume_impact_audit.txt"

def main():
    clean = pd.read_csv(CLEANED, low_memory=False)
    adj = pd.read_csv(ADJUSTED, low_memory=False)
    events = pd.read_csv(EVENTS, low_memory=False)
    audit = pd.read_csv(AUDIT, low_memory=False)

    for df in (clean, adj):
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        df["Symbol"] = df["Symbol"].astype(str).str.strip().str.upper()
        for c in ["Open", "High", "Low", "Last", "Close", "Prev Close", "VWAP", "Volume", "Turnover"]:
            if c in df:
                df[c] = pd.to_numeric(df[c], errors="coerce")

    events["Date"] = pd.to_datetime(events["Date"], errors="coerce")
    events["Symbol"] = events["Symbol"].astype(str).str.strip().str.upper()
    events["Factor"] = pd.to_numeric(events["Factor"], errors="coerce")

    audit["Date"] = pd.to_datetime(audit["Date"], errors="coerce")
    audit["Symbol"] = audit["Symbol"].astype(str).str.strip().str.upper()
    audit["Factor"] = pd.to_numeric(audit["Factor"], errors="coerce")

    lines = []
    def p(s=""): lines.append(str(s))

    p("="*110)
    p("READ-ONLY CORPORATE-ACTION ENGINE / VOLUME IMPACT AUDIT")
    p("No files will be modified.")
    p("="*110)

    p("1. EVENT ACTION CLASSIFICATION")
    p(f"Events: {len(events)}; unique symbols: {events['Symbol'].nunique()}")
    if "Action" in events:
        p(events.groupby(["Action"], dropna=False).agg(
            events=("Factor","size"),
            symbols=("Symbol","nunique"),
            min_factor=("Factor","min"),
            max_factor=("Factor","max")
        ).to_string())
    p()
    p("FULL EVENT REGISTER:")
    p(events.sort_values(["Symbol","Date"]).to_string(index=False, max_rows=250))
    p()

    p("2. ENGINE SOURCE — RELEVANT LINES")
    if ENGINE.exists():
        src = ENGINE.read_text(encoding="utf-8", errors="replace").splitlines()
        needles = ["PRICE_COLUMNS", "VOLUME", "Turnover", "before_mask", "event_mask", "Factor", "divide", "multiply"]
        shown = set()
        for i, line in enumerate(src):
            if any(n.lower() in line.lower() for n in needles):
                lo, hi = max(0, i-2), min(len(src), i+3)
                for j in range(lo, hi):
                    if j not in shown:
                        p(f"{j+1:04d}: {src[j]}")
                        shown.add(j)
                p("---")
    else:
        p(f"Engine source not found: {ENGINE}")
    p()

    p("3. PRICE / VOLUME CHANGE COMPARISON")
    merged = clean.merge(adj, on=["Date","Symbol"], suffixes=("_clean","_adj"), how="inner")
    for col in ["Close", "VWAP", "Volume", "Turnover"]:
        a, b = f"{col}_clean", f"{col}_adj"
        if a not in merged or b not in merged:
            continue
        x = pd.to_numeric(merged[a], errors="coerce")
        y = pd.to_numeric(merged[b], errors="coerce")
        valid = x.notna() & y.notna() & x.ne(0)
        ratio = y[valid] / x[valid]
        changed = ~np.isclose(x[valid], y[valid], rtol=1e-10, atol=1e-10)
        p(f"{col:10s}: comparable={int(valid.sum()):,}; changed={int(changed.sum()):,}; "
          f"median adjusted/cleaned={ratio.median():.8f}; p05={ratio.quantile(.05):.8f}; p95={ratio.quantile(.95):.8f}")
    p()

    p("4. IMPLIED HISTORICAL VOLUME FACTOR FOR EACH EVENT")
    p("For each event, compares adjusted vs cleaned volume on rows before the event date.")
    p("If volume is unchanged, median ratio should be 1. A split/bonus share-count adjustment typically requires inverse price factor.")
    for e in events.sort_values(["Symbol","Date"]).itertuples(index=False):
        part = merged[(merged["Symbol"] == e.Symbol) & (merged["Date"] < e.Date)]
        if part.empty:
            p(f"{e.Symbol:12s} {e.Date.date()} factor={e.Factor}: no pre-event overlap")
            continue
        x = pd.to_numeric(part["Volume_clean"], errors="coerce")
        y = pd.to_numeric(part["Volume_adj"], errors="coerce")
        valid = x.notna() & y.notna() & x.ne(0)
        if not valid.any():
            p(f"{e.Symbol:12s} {e.Date.date()} factor={e.Factor}: no valid volume")
        else:
            r = y[valid] / x[valid]
            p(f"{e.Symbol:12s} {e.Date.date()} factor={e.Factor:>8}: "
              f"rows={int(valid.sum()):>6}; adjusted/cleaned volume median={r.median():.8f}; "
              f"expected inverse-price-factor candidate={1/float(e.Factor):.8f}")
    p()

    p("5. EVENT REGISTER VS ADJUSTMENT AUDIT")
    p(f"Register rows={len(events)}; audit rows={len(audit)}")
    keys = ["Date","Symbol","Factor"]
    reg_keys = events[keys].copy()
    aud_keys = audit[keys].copy()
    missing_audit = reg_keys.merge(aud_keys.drop_duplicates(), on=keys, how="left", indicator=True).query("_merge=='left_only'")
    extra_audit = aud_keys.merge(reg_keys.drop_duplicates(), on=keys, how="left", indicator=True).query("_merge=='left_only'")
    p(f"Register events missing from audit: {len(missing_audit)}")
    p(f"Audit events absent from register: {len(extra_audit)}")
    if "Status" in audit:
        p("Audit statuses:")
        p(audit["Status"].value_counts(dropna=False).to_string())
    p()

    p("6. CONCLUSIONS / CAUTIONS")
    p("- Current output has exact key coverage but key coverage alone does not establish economic consistency.")
    p("- Do not multiply historical volume by event factors until Action semantics are reviewed event by event.")
    p("- A bonus/split generally changes share count and requires a corresponding volume convention if preserving traded value.")
    p("- Special price discovery or non-share-count price adjustments must not automatically change volume.")
    p("- No data or source files were modified.")
    p("="*110)

    OUT.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nReport saved: {OUT}")

if __name__ == "__main__":
    main()
