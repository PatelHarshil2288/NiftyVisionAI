import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = ROOT / "data" / "processed" / "nifty50_adjusted_prices.csv"
OUTPUT_FILE = ROOT / "data" / "processed" / "portfolio_screening_adjusted_summary.csv"

df = pd.read_csv(INPUT_FILE)
df["Date"] = pd.to_datetime(df["Date"])
df["Close"] = pd.to_numeric(df["Close"], errors="coerce")

# Historical decade window
df = df[
    (df["Date"] >= "2011-01-01")
    & (df["Date"] <= "2021-04-30")
].copy()

df = df.sort_values(["Symbol", "Date"])

# Recalculate daily returns from adjusted Close prices
df["Adjusted_Daily_Return"] = (
    df.groupby("Symbol")["Close"].pct_change()
)

results = []

for symbol, stock in df.groupby("Symbol"):
    stock = stock.dropna(subset=["Close", "Adjusted_Daily_Return"])

    if len(stock) < 252:
        continue

    first_close = stock["Close"].iloc[0]
    last_close = stock["Close"].iloc[-1]

    years = (
        stock["Date"].iloc[-1] - stock["Date"].iloc[0]
    ).days / 365.25

    cagr = (
        (last_close / first_close) ** (1 / years) - 1
        if first_close > 0 and years > 0
        else np.nan
    )

    daily_returns = stock["Adjusted_Daily_Return"]
    daily_std = daily_returns.std()

    annualized_volatility = daily_std * np.sqrt(252)

    sharpe_approx = (
        daily_returns.mean() / daily_std * np.sqrt(252)
        if daily_std > 0
        else np.nan
    )

    running_peak = stock["Close"].cummax()
    drawdown = stock["Close"] / running_peak - 1
    max_drawdown = drawdown.min()

    results.append({
        "Symbol": symbol,
        "Observations": len(stock),
        "Close_First_Adjusted": first_close,
        "Close_Last_Adjusted": last_close,
        "Close_Only_CAGR": cagr,
        "Annualized_Volatility": annualized_volatility,
        "Approx_Sharpe_Zero_Rf": sharpe_approx,
        "Max_Drawdown": max_drawdown,
    })

summary = pd.DataFrame(results)

summary = summary.sort_values(
    "Approx_Sharpe_Zero_Rf",
    ascending=False,
)

summary.to_csv(OUTPUT_FILE, index=False)

print("Adjusted portfolio screening summary saved.")
print(f"Stocks screened: {len(summary)}")
print(f"Output: {OUTPUT_FILE}")
print()
print(summary.head(20).round(4).to_string(index=False))
