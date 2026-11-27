
from pathlib import Path

import numpy as np
import pandas as pd


INPUT_FILE = Path("data/processed/nifty50_features.csv")
OUTPUT_FILE = Path("data/processed/price_anomalies.csv")

df = pd.read_csv(INPUT_FILE, parse_dates=["Date"])
df = df.sort_values(["Symbol", "Date"]).reset_index(drop=True)

# Previous recorded close for the same stock
df["Previous_Record_Close"] = (
    df.groupby("Symbol")["Close"].shift(1)
)

# Price ratios useful for spotting discontinuities
df["Close_to_PrevClose_Ratio"] = (
    df["Close"] / df["Prev Close"]
)

df["Open_to_PrevClose_Ratio"] = (
    df["Open"] / df["Prev Close"]
)

# Flag unusually large daily moves
df["Extreme_Return_Flag"] = (
    df["Daily_Return"].abs() >= 0.20
)

# Flag large gaps between the previous close and today's open
df["Large_Overnight_Gap_Flag"] = (
    (df["Open_to_PrevClose_Ratio"] - 1).abs() >= 0.20
)

# Check whether OHLC values are internally consistent
df["OHLC_Consistency_Flag"] = (
    (df["High"] < df["Low"])
    | (df["High"] < df["Open"])
    | (df["High"] < df["Close"])
    | (df["Low"] > df["Open"])
    | (df["Low"] > df["Close"])
)

# Keep rows needing investigation
anomalies = df[
    df["Extreme_Return_Flag"]
    | df["Large_Overnight_Gap_Flag"]
    | df["OHLC_Consistency_Flag"]
].copy()

columns = [
    "Date",
    "Symbol",
    "Previous_Record_Close",
    "Prev Close",
    "Open",
    "High",
    "Low",
    "Close",
    "Daily_Return",
    "Close_to_PrevClose_Ratio",
    "Open_to_PrevClose_Ratio",
    "Extreme_Return_Flag",
    "Large_Overnight_Gap_Flag",
    "OHLC_Consistency_Flag",
]

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
anomalies[columns].to_csv(OUTPUT_FILE, index=False)

print("\n=== Price Anomaly Audit ===")
print("Rows reviewed:", len(df))
print("Rows flagged:", len(anomalies))
print("Output:", OUTPUT_FILE.resolve())

print("\nFlag counts:")
print("Extreme returns:", df["Extreme_Return_Flag"].sum())
print("Large overnight gaps:", df["Large_Overnight_Gap_Flag"].sum())
print("OHLC inconsistencies:", df["OHLC_Consistency_Flag"].sum())

print("\nLargest price discontinuities:")
print(
    anomalies.nlargest(20, "Daily_Return", keep="all")[columns]
    .to_string(index=False)
)

print("\nLargest negative returns:")
print(
    anomalies.nsmallest(20, "Daily_Return", keep="all")[columns]
    .to_string(index=False)
)
