from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

files = {
    "adjusted_prices": ROOT / "data" / "processed" / "nifty50_adjusted_prices.csv",
    "corporate_action_events": ROOT / "data" / "processed" / "corporate_action_events.csv",
    "adjustment_audit": ROOT / "data" / "processed" / "corporate_action_adjustment_audit.csv",
}

def find_col(columns, candidates):
    lookup = {str(c).strip().lower(): c for c in columns}
    for candidate in candidates:
        if candidate in lookup:
            return lookup[candidate]
    return None

for label, path in files.items():
    print("\n" + "=" * 75)
    print(label.upper())
    print("Path:", path)
    print("Exists:", path.exists())

    if not path.exists():
        continue

    df = pd.read_csv(path)
    print("Shape:", df.shape)
    print("Columns:", df.columns.tolist())

    symbol_col = find_col(
        df.columns, ["symbol", "ticker", "stock", "company", "tradingsymbol"]
    )
    date_col = find_col(
        df.columns, ["date", "timestamp", "trade_date", "ex_date", "event_date"]
    )

    if symbol_col is None:
        print("No obvious symbol column; showing first 5 rows:")
        print(df.head(5).to_string(index=False))
        continue

    symbols = df[symbol_col].astype(str).str.upper().str.strip()
    mask = symbols.isin(["BHEL", "TATAPOWER"])

    # Also catch descriptions or event labels containing company tickers.
    if not mask.any():
        mask = df.astype(str).apply(
            lambda col: col.str.upper().str.contains(
                r"\b(BHEL|TATAPOWER)\b", regex=True, na=False
            )
        ).any(axis=1)

    subset = df.loc[mask].copy()

    if date_col and not subset.empty:
        subset["_parsed_date"] = pd.to_datetime(
            subset[date_col], errors="coerce"
        )
        subset = subset[
            subset["_parsed_date"].between(
                "2011-09-20", "2011-10-10"
            )
        ].sort_values("_parsed_date")

    print("Matching rows near split dates:", len(subset))
    if not subset.empty:
        print(subset.head(60).to_string(index=False))
    else:
        print("No matching BHEL/TATAPOWER rows found.")

print("\nRead-only inspection complete. No files modified.")
