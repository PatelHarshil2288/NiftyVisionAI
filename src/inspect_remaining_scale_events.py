from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FILE = ROOT / "data" / "processed" / "nifty50_cleaned.csv"

df = pd.read_csv(FILE)
df["Date"] = pd.to_datetime(df["Date"])

events = [
    ("UNIPHOS", "2005-09-27"),
]

for symbol, event_date in events:
    event_date = pd.Timestamp(event_date)

    print("\n" + "=" * 70)
    print(f"{symbol} around {event_date.date()}")
    print("=" * 70)

    subset = df[
        (df["Symbol"] == symbol)
        & (df["Date"].between(
            event_date - pd.DateOffset(days=12),
            event_date + pd.DateOffset(days=12)
        ))
    ].sort_values("Date")

    print(subset[["Date", "Open", "High", "Low", "Close"]].to_string(index=False))
