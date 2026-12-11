from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
INPUT = ROOT / "data" / "processed" / "nifty50_adjusted_prices.csv"
OUTPUT = ROOT / "data" / "processed" / "nifty50_features_v2.csv"

df = pd.read_csv(INPUT, parse_dates=["Date"])

required = ["Date", "Symbol", "Prev Close", "Close"]
missing = [c for c in required if c not in df.columns]
if missing:
    raise ValueError(f"Missing required columns: {missing}")

if df[["Date", "Symbol"]].isna().any().any():
    raise ValueError("Missing Date or Symbol values.")

if df.duplicated(["Date", "Symbol"]).any():
    raise ValueError("Duplicate Date-Symbol keys detected.")

df = df.sort_values(["Symbol", "Date"]).reset_index(drop=True)

for col in ["Prev Close", "Close"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

if (df["Close"].dropna() <= 0).any():
    raise ValueError("Non-positive Close prices detected.")

previous_close = df.groupby("Symbol")["Close"].shift(1)
previous_date = df.groupby("Symbol")["Date"].shift(1)

calendar_gap = (df["Date"] - previous_date).dt.days

df["Daily_Return"] = df["Close"] / previous_close - 1

source_prev_close = df["Prev Close"]

use_source = (
    calendar_gap.gt(7)
    & source_prev_close.gt(0)
    & df["Close"].notna()
)

source_return = df["Close"] / source_prev_close - 1
df.loc[use_source, "Daily_Return"] = source_return.loc[use_source]

df["Log_Return"] = np.log1p(df["Daily_Return"])

df["Volatility_21D"] = (
    df.groupby("Symbol")["Daily_Return"]
    .transform(lambda x: x.rolling(21, min_periods=21).std())
)

df["Volatility_21D_Annualized"] = (
    df["Volatility_21D"] * np.sqrt(252)
)

if not np.isfinite(
    df["Daily_Return"].dropna().to_numpy()
).all():
    raise ValueError("Non-finite daily returns detected.")

if (df["Daily_Return"].dropna() <= -1).any():
    raise ValueError("Daily return <= -100%; investigate price continuity.")

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT, index=False)

extreme = df.loc[
    df["Daily_Return"].abs().gt(0.20),
    ["Date", "Symbol", "Prev Close", "Close", "Daily_Return"]
]

print("FEATURE ENGINEERING V2 COMPLETE")
print("Input:", INPUT)
print("Output:", OUTPUT)
print("Rows:", len(df))
print("Unique symbols:", df["Symbol"].nunique())
print("Date range:", df["Date"].min().date(), "to", df["Date"].max().date())
print("Duplicate keys:", df.duplicated(["Date", "Symbol"]).sum())
print("Long-gap rows using source Prev Close:", int(use_source.sum()))
print("Missing Daily_Return:", int(df["Daily_Return"].isna().sum()))
print("Missing Volatility_21D:", int(df["Volatility_21D"].isna().sum()))
print("Daily returns with absolute value >20%:", len(extreme))
print("\nLargest absolute daily returns:")
print(
    df.loc[df["Daily_Return"].notna()]
    .assign(Abs_Return=lambda x: x["Daily_Return"].abs())
    .nlargest(15, "Abs_Return")[
        ["Date", "Symbol", "Daily_Return"]
    ].to_string(index=False)
)
