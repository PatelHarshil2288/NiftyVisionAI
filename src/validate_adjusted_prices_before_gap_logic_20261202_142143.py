from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = ROOT / "data" / "processed" / "nifty50_adjusted_prices.csv"
OUTPUT_FILE = ROOT / "data" / "processed" / "adjusted_price_anomalies.csv"

df = pd.read_csv(INPUT_FILE)
df["Date"] = pd.to_datetime(df["Date"])

for column in ["Prev Close", "Open", "High", "Low", "Close"]:
    df[column] = pd.to_numeric(df[column], errors="coerce")

df = df.sort_values(["Symbol", "Date"]).copy()

# Recalculate returns from adjusted Close
df["Adjusted_Daily_Return"] = (
    df.groupby("Symbol")["Close"].pct_change()
)

# Recalculate overnight gap using adjusted previous record close
df["Adjusted_Overnight_Gap"] = (
    df["Open"] / df["Prev Close"] - 1
)

# Identify unusually large daily moves and gaps
return_threshold = 0.25
gap_threshold = 0.20

anomalies = df[
    (df["Adjusted_Daily_Return"].abs() >= return_threshold)
    | (df["Adjusted_Overnight_Gap"].abs() >= gap_threshold)
].copy()

anomalies["Return_Flag"] = (
    anomalies["Adjusted_Daily_Return"].abs() >= return_threshold
)

anomalies["Gap_Flag"] = (
    anomalies["Adjusted_Overnight_Gap"].abs() >= gap_threshold
)

anomalies = anomalies[
    [
        "Date",
        "Symbol",
        "Prev Close",
        "Open",
        "High",
        "Low",
        "Close",
        "Adjusted_Daily_Return",
        "Adjusted_Overnight_Gap",
        "Return_Flag",
        "Gap_Flag",
    ]
].sort_values(
    ["Date", "Symbol"]
)

anomalies.to_csv(OUTPUT_FILE, index=False)

print("Adjusted-price anomaly validation complete.")
print(f"Rows scanned: {len(df):,}")
print(f"Anomalies flagged: {len(anomalies):,}")
print(f"Return threshold: {return_threshold:.0%}")
print(f"Overnight gap threshold: {gap_threshold:.0%}")
print(f"Output: {OUTPUT_FILE}")
print()
print("Largest absolute daily returns:")
print(
    anomalies.assign(
        Abs_Return=anomalies["Adjusted_Daily_Return"].abs()
    )
    .nlargest(15, "Abs_Return")[
        ["Date", "Symbol", "Adjusted_Daily_Return", "Adjusted_Overnight_Gap"]
    ]
    .to_string(index=False)
)

print()
print("Largest absolute overnight gaps:")
print(
    anomalies.assign(
        Abs_Gap=anomalies["Adjusted_Overnight_Gap"].abs()
    )
    .nlargest(15, "Abs_Gap")[
        ["Date", "Symbol", "Adjusted_Daily_Return", "Adjusted_Overnight_Gap"]
    ]
    .to_string(index=False)
)

