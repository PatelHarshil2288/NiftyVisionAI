import pandas as pd

raw_path = "data/raw/NIFTY50_all.csv"
candidate_path = "data/processed/price_scale_discontinuity_candidates.csv"
event_path = "data/processed/corporate_action_events.csv"

missing_pairs = [
    ("2017-01-04", "JSWSTEEL"),
    ("2015-03-19", "TECHM"),
    ("2015-03-19", "HCLTECH"),
    ("2017-06-13", "WIPRO"),
    ("2012-07-13", "BPCL"),
    ("2017-12-21", "M&M"),
    ("2016-07-13", "BPCL"),
    ("2019-07-09", "GAIL"),
    ("2019-12-05", "HCLTECH"),
    ("2019-09-19", "HDFCBANK"),
    ("2018-09-04", "INFY"),
    ("2013-07-29", "SUNPHARMA"),
]

df = pd.read_csv(raw_path)
df["Date"] = pd.to_datetime(df["Date"])

for date_text, symbol in missing_pairs:
    date = pd.Timestamp(date_text)
    stock = df[df["Symbol"] == symbol].sort_values("Date")

    rows = stock[
        (stock["Date"] >= date - pd.Timedelta(days=7))
        & (stock["Date"] <= date + pd.Timedelta(days=7))
    ]

    print(f"\n{'=' * 75}")
    print(f"{symbol} | candidate date: {date_text}")
    print(
        rows[
            ["Date", "Prev Close", "Open", "High", "Low", "Close", "Volume"]
        ].to_string(index=False)
    )
    