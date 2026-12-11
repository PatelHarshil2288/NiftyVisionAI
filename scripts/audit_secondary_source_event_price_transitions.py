from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EVENT_FILE = ROOT / "data" / "processed" / "corporate_action_events.csv"
PRICE_FILE = ROOT / "data" / "processed" / "nifty50_cleaned.csv"
OUTPUT_FILE = ROOT / "data" / "processed" / "secondary_source_event_price_transition_audit.csv"

PRICE_FIELDS = ["Prev Close", "Open", "High", "Low", "Close", "Volume"]


def main():
    if not EVENT_FILE.exists():
        raise FileNotFoundError(f"Missing event register: {EVENT_FILE}")
    if not PRICE_FILE.exists():
        raise FileNotFoundError(f"Missing cleaned prices: {PRICE_FILE}")

    events = pd.read_csv(EVENT_FILE)
    prices = pd.read_csv(PRICE_FILE)

    required_events = {"Date", "Symbol", "Factor", "Action", "Verification"}
    required_prices = {"Date", "Symbol", *PRICE_FIELDS}
    missing_events = required_events - set(events.columns)
    missing_prices = required_prices - set(prices.columns)
    if missing_events:
        raise ValueError(f"Event register missing columns: {sorted(missing_events)}")
    if missing_prices:
        raise ValueError(f"Cleaned price file missing columns: {sorted(missing_prices)}")

    events["Date"] = pd.to_datetime(events["Date"], errors="coerce")
    prices["Date"] = pd.to_datetime(prices["Date"], errors="coerce")
    events["Factor"] = pd.to_numeric(events["Factor"], errors="coerce")
    for col in PRICE_FIELDS:
        prices[col] = pd.to_numeric(prices[col], errors="coerce")

    secondary = events[
        events["Verification"].astype(str).str.contains("Secondary source", case=False, na=False)
    ].copy()
    if secondary.empty:
        raise ValueError("No events labelled 'Secondary source' were found.")

    duplicate_keys = prices.duplicated(["Date", "Symbol"], keep=False)
    if duplicate_keys.any():
        sample = prices.loc[duplicate_keys, ["Date", "Symbol"]].head(10)
        raise ValueError(
            "Cleaned price file has duplicate Date+Symbol rows. Sample:\n"
            + sample.to_string(index=False)
        )

    rows = []
    for _, event in secondary.sort_values(["Date", "Symbol"]).iterrows():
        symbol = str(event["Symbol"]).strip()
        event_date = event["Date"]
        subset = prices.loc[prices["Symbol"].astype(str).str.strip().eq(symbol)].copy()
        subset = subset.sort_values("Date").reset_index(drop=True)
        if pd.isna(event_date):
            rows.append({"Symbol": symbol, "Event_Date": None, "Factor": event["Factor"],
                         "Action": event["Action"], "Status": "INVALID_EVENT_DATE"})
            continue

        exact_positions = subset.index[subset["Date"].eq(event_date)].tolist()
        if not exact_positions:
            rows.append({"Symbol": symbol, "Event_Date": event_date.date().isoformat(),
                         "Factor": event["Factor"], "Action": event["Action"],
                         "Status": "EVENT_DATE_NOT_FOUND_IN_PRICE_DATA"})
            continue

        pos = exact_positions[0]
        for offset in range(-2, 3):
            idx = pos + offset
            if idx < 0 or idx >= len(subset):
                continue
            r = subset.iloc[idx]
            rows.append({
                "Symbol": symbol,
                "Event_Date": event_date.date().isoformat(),
                "Factor": event["Factor"],
                "Action": event["Action"],
                "Verification": event["Verification"],
                "Window_Position": { -2: "T-2", -1: "T-1", 0: "EVENT_DATE", 1: "T+1", 2: "T+2"}[offset],
                "Observed_Date": r["Date"].date().isoformat(),
                "Prev_Close": r["Prev Close"],
                "Open": r["Open"],
                "High": r["High"],
                "Low": r["Low"],
                "Close": r["Close"],
                "Volume": r["Volume"],
                "PrevClose_to_Close_Ratio": (
                    r["Prev Close"] / r["Close"]
                    if pd.notna(r["Prev Close"]) and pd.notna(r["Close"]) and r["Close"] != 0
                    else None
                ),
                "Close_to_PrevDayClose_Ratio": (
                    r["Close"] / subset.iloc[idx - 1]["Close"]
                    if idx > 0 and pd.notna(r["Close"]) and pd.notna(subset.iloc[idx - 1]["Close"])
                    and subset.iloc[idx - 1]["Close"] != 0
                    else None
                ),
                "Status": "WINDOW_ROW",
            })

    out = pd.DataFrame(rows)
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUTPUT_FILE, index=False)

    print("SECONDARY-SOURCE EVENT PRICE TRANSITION AUDIT")
    print("=" * 58)
    print(f"Secondary-source events: {len(secondary)}")
    print(f"Output rows: {len(out)}")
    print(f"Events absent from price data: {(out['Status'] == 'EVENT_DATE_NOT_FOUND_IN_PRICE_DATA').sum()}")
    print(f"Invalid event dates: {(out['Status'] == 'INVALID_EVENT_DATE').sum()}")
    print(f"Output: {OUTPUT_FILE}")
    print("\nEvent-date observations:")
    event_rows = out[out.get("Window_Position", pd.Series(index=out.index, dtype=object)).eq("EVENT_DATE")]
    if not event_rows.empty:
        print(event_rows[["Symbol", "Event_Date", "Factor", "Action", "Prev_Close", "Open", "Close", "Volume"]].to_string(index=False))
    print("\nNOTE: A price discontinuity is a diagnostic, not independent proof of an event or its legal ex-date.")


if __name__ == "__main__":
    main()
