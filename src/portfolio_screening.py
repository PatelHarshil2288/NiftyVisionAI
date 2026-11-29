import numpy as np
import pandas as pd

df = pd.read_csv("data/processed/nifty50_features.csv")
df["Date"] = pd.to_datetime(df["Date"])

# Historical decade window used for Task 1
df = df[
    (df["Date"] >= "2011-01-01")
    & (df["Date"] <= "2021-04-30")
].copy()

df = df.sort_values(["Symbol", "Date"])

results = []

for symbol, stock in df.groupby("Symbol"):
    stock = stock.dropna(subset=["Close", "Daily_Return"])

    if len(stock) < 252:
        continue

    first_close = stock["Close"].iloc[0]
    last_close = stock["Close"].iloc[-1]

    years = (
        stock["Date"].iloc[-1] - stock["Date"].iloc[0]
    ).days / 365.25

    # Close-only annualized return; dividends are not included
    cagr = (
        (last_close / first_close) ** (1 / years) - 1
        if first_close > 0 and years > 0
        else np.nan
    )

    daily_returns = stock["Daily_Return"]

    annualized_volatility = (
        daily_returns.std() * np.sqrt(252)
    )

    sharpe_approx = (
        daily_returns.mean() / daily_returns.std() * np.sqrt(252)
        if daily_returns.std() > 0
        else np.nan
    )

    running_peak = stock["Close"].cummax()
    drawdown = stock["Close"] / running_peak - 1
    max_drawdown = drawdown.min()

    results.append({
        "Symbol": symbol,
        "Observations": len(stock),
        "Close_First": first_close,
        "Close_Last": last_close,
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

summary.to_csv(
    "data/processed/portfolio_screening_summary.csv",
    index=False,
)

print("Portfolio screening summary saved.")
print(summary.head(20).round(4).to_string(index=False))