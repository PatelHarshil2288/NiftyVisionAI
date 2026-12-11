from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = ROOT / "data" / "processed" / "nifty50_cleaned.csv"
EVENT_FILE = ROOT / "data" / "processed" / "corporate_action_events.csv"
OUTPUT_FILE = ROOT / "data" / "processed" / "nifty50_adjusted_prices.csv"
AUDIT_FILE = ROOT / "data" / "processed" / "corporate_action_adjustment_audit.csv"

PRICE_COLUMNS = ["Prev Close", "Open", "High", "Low", "Last", "Close", "VWAP"]

# Historical ticker aliases mapped to their current company ticker.
# Keep original Symbol values in the dataset for traceability.
COMPANY_ALIASES = {
    "HINDUNILVR": ["HINDLEVER"],
    "HEROMOTOCO": ["HEROHONDA"],
    "HINDALCO": ["HINDALC0"],
    "INFY": ["INFOSYSTCH"],
    "AXISBANK": ["UTIBANK"],
    "TATASTEEL": ["TISCO"],
    "BAJFINANCE": ["BAJAUTOFIN"],

    # Additional historical ticker aliases
    "TATAMOTORS": ["TELCO"],
    "BHARTIARTL": ["BHARTI"],
    "ZEEL": ["ZEETELE"],
    "KOTAKBANK": ["KOTAKMAH"],
    "JSWSTEEL": ["JSWSTL"],
    "UPL": ["UNIPHOS"],
}



def main():
    df = pd.read_csv(INPUT_FILE)
    events = pd.read_csv(EVENT_FILE)

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    events["Date"] = pd.to_datetime(events["Date"], errors="coerce")
    events["Factor"] = pd.to_numeric(events["Factor"], errors="coerce")

    if df["Date"].isna().any():
        raise ValueError("Invalid dates found in cleaned dataset.")

    if events[["Date", "Symbol", "Factor"]].isna().any().any():
        raise ValueError("Missing or invalid event date, symbol, or factor.")

    if (events["Factor"] <= 1).any():
        raise ValueError("Corporate action factors must be greater than 1.")

    if events.duplicated(["Date", "Symbol"]).any():
        raise ValueError("Duplicate corporate action event dates found.")

    missing_symbols = sorted(set(events["Symbol"]) - set(df["Symbol"]))
    if missing_symbols:
        raise ValueError(f"Event symbols missing from dataset: {missing_symbols}")

    adjusted = df.copy()

    for column in PRICE_COLUMNS:
        if column in adjusted.columns:
            adjusted[column] = pd.to_numeric(adjusted[column], errors="coerce")

    audit_rows = []

    for event in events.sort_values(["Symbol", "Date"]).itertuples(index=False):
        event_date = event.Date
        symbol = event.Symbol
        factor = float(event.Factor)

        # Adjust all price fields before the event date.
        company_symbols = [symbol] + COMPANY_ALIASES.get(symbol, [])

        before_mask = (
            adjusted["Symbol"].isin(company_symbols)
            & (adjusted["Date"] < event_date)
        )

        # On the event date, adjust Prev Close only so it matches
        # the post-action scale of that day's OHLC prices.
        event_mask = (
            (adjusted["Symbol"] == symbol)
            & (adjusted["Date"] == event_date)
        )

        rows_affected = int(before_mask.sum())

        for column in PRICE_COLUMNS:
            if column in adjusted.columns:
                adjusted.loc[before_mask, column] = (
                    adjusted.loc[before_mask, column] / factor
                )

        if "Prev Close" in adjusted.columns:
            adjusted.loc[event_mask, "Prev Close"] = (
                adjusted.loc[event_mask, "Prev Close"] / factor
            )

        audit_rows.append({
            "Date": event_date,
            "Symbol": symbol,
            "Factor": factor,
            "Rows_Adjusted": rows_affected,
            "Verification": event.Verification,
            "Status": "Adjusted earlier prices and event-date Prev Close",
        })

    adjusted["Date"] = adjusted["Date"].dt.strftime("%Y-%m-%d")

    adjusted.to_csv(OUTPUT_FILE, index=False)
    pd.DataFrame(audit_rows).to_csv(AUDIT_FILE, index=False)

    print("Corporate-action price adjustment complete.")
    print(f"Input rows: {len(df):,}")
    print(f"Output rows: {len(adjusted):,}")
    print(f"Events processed: {len(events):,}")
    print(f"Adjusted dataset: {OUTPUT_FILE}")
    print(f"Adjustment audit: {AUDIT_FILE}")
    print()
    print("Note: provisional events remain unverified.")
    print("Prices are split/bonus-scale adjusted, not dividend-adjusted.")


if __name__ == "__main__":
    main()