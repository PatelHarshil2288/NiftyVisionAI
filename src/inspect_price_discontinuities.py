import pandas as pd

df = pd.read_csv("data/processed/nifty50_features.csv")
df["Date"] = pd.to_datetime(df["Date"])

cases = [
    ("EICHERMOT", "2020-08-24"),
    ("BAJFINANCE", "2016-09-08"),
    ("BRITANNIA", "2018-11-29"),
]

columns = [
    "Date", "Symbol", "Prev Close",
    "Open", "High", "Low", "Close",
    "Daily_Return",
]

for symbol, date in cases:
    target_date = pd.Timestamp(date)

    nearby = df[
        (df["Symbol"] == symbol)
        & (
            df["Date"].between(
                target_date - pd.Timedelta(days=5),
                target_date + pd.Timedelta(days=3),
            )
        )
    ].sort_values("Date")

    print(f"\n--- {symbol} | {date} ---")
    print(nearby[columns].to_string(index=False))
    