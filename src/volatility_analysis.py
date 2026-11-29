import pandas as pd
import numpy as np

INPUT = "data/processed/nifty50_features.csv"
OUTPUT = "data/processed/decade_volatility_indicators.csv"

df = pd.read_csv(INPUT, parse_dates=["Date"])
df = df[df["Date"].between("2011-01-01", "2021-04-30")].copy()
df = df.sort_values(["Symbol", "Date"])

g = df.groupby("Symbol", group_keys=False)

df["True_Range"] = pd.concat(
    [
        df["High"] - df["Low"],
        (df["High"] - df["Prev Close"]).abs(),
        (df["Low"] - df["Prev Close"]).abs(),
    ],
    axis=1,
).max(axis=1)

df["ATR_14"] = g["True_Range"].transform(
    lambda s: s.rolling(14, min_periods=14).mean()
)
df["ATR_14_Pct"] = df["ATR_14"] / df["Close"]

df["Overnight_Gap_Pct"] = (
    df["Open"] / df["Prev Close"] - 1
)

df["Intraday_Range_Pct"] = (
    df["High"] - df["Low"]
) / df["Prev Close"]

df["Volume_MA_21"] = g["Volume"].transform(
    lambda s: s.rolling(21, min_periods=21).mean()
)
df["Volume_Spike_Ratio"] = df["Volume"] / df["Volume_MA_21"]

df["Running_Peak"] = g["Close"].cummax()
df["Drawdown"] = df["Close"] / df["Running_Peak"] - 1

threshold = df["Daily_Return"].abs().quantile(0.95)
df["Extreme_Return_Flag"] = (
    df["Daily_Return"].abs() >= threshold
).astype("Int64")

df.to_csv(OUTPUT, index=False)

print("Saved:", OUTPUT)
print("Rows:", len(df))
print("Stocks:", df["Symbol"].nunique())
print("Extreme absolute daily-return threshold:", round(threshold, 6))
print("\nNew indicator missing values:")
print(
    df[
        [
            "ATR_14",
            "ATR_14_Pct",
            "Overnight_Gap_Pct",
            "Intraday_Range_Pct",
            "Volume_Spike_Ratio",
            "Drawdown",
        ]
    ].isna().sum().to_string()
)
