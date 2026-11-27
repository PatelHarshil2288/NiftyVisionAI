from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FEATURES_FILE = ROOT / "data" / "processed" / "nifty50_features.csv"
ANOMALIES_FILE = ROOT / "data" / "processed" / "price_anomalies.csv"

df = pd.read_csv(FEATURES_FILE, parse_dates=["Date"])
anomalies = pd.read_csv(ANOMALIES_FILE, parse_dates=["Date"])

df = df.sort_values(["Symbol", "Date"]).reset_index(drop=True)

# Select the most suspicious price-ratio records
ratio = anomalies["Close_to_PrevClose_Ratio"]

candidates = anomalies[
    ratio.between(0.08, 0.12)
    | ratio.between(0.18, 0.22)
    | ratio.between(0.45, 0.55)
].copy()

# Show the event and two records before/after it
for _, event in candidates.iterrows():
    symbol = event["Symbol"]
    event_date = event["Date"]

    stock = df[df["Symbol"] == symbol].reset_index(drop=True)
    matches = stock.index[stock["Date"] == event_date]

    if len(matches) == 0:
        continue

    position = matches[0]
    start = max(0, position - 2)
    end = min(len(stock), position + 3)

    print(
        f"\n{'=' * 75}\n"
        f"Symbol: {symbol} | Event date: {event_date.date()}\n"
        f"Close / Prev Close ratio: "
        f"{event['Close_to_PrevClose_Ratio']:.4f}"
    )

    print(
        stock.iloc[start:end][
            [
                "Date",
                "Prev Close",
                "Open",
                "High",
                "Low",
                "Close",
                "Daily_Return",
            ]
        ].to_string(index=False)
    )
