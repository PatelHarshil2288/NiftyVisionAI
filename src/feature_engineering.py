
from pathlib import Path

import numpy as np
import pandas as pd


# Project paths
INPUT_FILE = Path("data/processed/nifty50_adjusted_prices.csv")
OUTPUT_FILE = Path("data/processed/nifty50_features.csv")

# Load cleaned dataset
df = pd.read_csv(INPUT_FILE, parse_dates=["Date"])

# Sort before calculating time-series features
df = df.sort_values(["Symbol", "Date"]).reset_index(drop=True)

# Calculate returns independently for each stock
grouped_close = df.groupby("Symbol")["Close"]

previous_row_close = grouped_close.shift(1)
previous_row_date = df.groupby("Symbol")["Date"].shift(1)

df["Daily_Return"] = (
    df["Close"] / previous_row_close - 1
)

# For long gaps in a symbol's stored history, use the source Prev Close.
# This avoids calculating a multi-month return as if it were one session.
calendar_gap_days = (df["Date"] - previous_row_date).dt.days
source_prev_close = pd.to_numeric(df["Prev Close"], errors="coerce")

use_source_prev_close = (
    calendar_gap_days.gt(7)
    & source_prev_close.gt(0)
    & df["Close"].notna()
)

source_return = df["Close"] / source_prev_close - 1

changed_return_count = (
    use_source_prev_close
    & ~np.isclose(
        df["Daily_Return"],
        source_return,
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )
).sum()

df.loc[use_source_prev_close, "Daily_Return"] = source_return.loc[
    use_source_prev_close
]

df["Log_Return"] = np.log1p(df["Daily_Return"])

print("Long-gap rows using source Prev Close:", int(use_source_prev_close.sum()))
print("Daily returns actually changed:", int(changed_return_count))

# Calculate 21-trading-session rolling volatility
df["Volatility_21D"] = (
    df.groupby("Symbol")["Daily_Return"]
    .transform(lambda returns: returns.rolling(window=21, min_periods=21).std())
)

# Annualize volatility using 252 trading sessions
df["Volatility_21D_Annualized"] = (
    df["Volatility_21D"] * np.sqrt(252)
)

# Save features without changing the cleaned source file
OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT_FILE, index=False)

print("\n=== Feature Engineering Complete ===")
print("Output:", OUTPUT_FILE.resolve())
print("Rows:", len(df))
print("Columns:", len(df.columns))
print("New features:")
print([
    "Daily_Return",
    "Log_Return",
    "Volatility_21D",
    "Volatility_21D_Annualized",
])
print("\nFeature missing values:")
print(
    df[
        [
            "Daily_Return",
            "Log_Return",
            "Volatility_21D",
            "Volatility_21D_Annualized",
        ]
    ].isna().sum()
)
