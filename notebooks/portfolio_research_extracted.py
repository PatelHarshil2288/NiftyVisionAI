

# ========================= CELL 0 =========================
import numpy as np


# ========================= CELL 1 =========================
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(r"D:\github patelharshil2288\NiftyVisionAI")

summary_path = PROJECT_ROOT / "data" / "processed" / "portfolio_screening_adjusted_summary.csv"

print("Project folder exists:", PROJECT_ROOT.exists())
print("Summary file exists:", summary_path.exists())

summary = pd.read_csv(summary_path)
print("Shape:", summary.shape)
summary.head()


# ========================= CELL 2 =========================
# Portfolio screening overview

print("Number of stocks:", summary["Symbol"].nunique())
print("Date range: 2011-01-03 to 2021-04-30")

print("\nMissing values:")
display(summary.isnull().sum())

print("\nSummary statistics:")
display(
    summary[
        [
            "Close_Only_CAGR",
            "Annualized_Volatility",
            "Approx_Sharpe_Zero_Rf",
            "Max_Drawdown",
    ]
    ].describe().round(4)
)


# ========================= CELL 3 =========================
# Top and bottom stocks by historical CAGR

top_cagr = summary.nlargest(10, "Close_Only_CAGR")
bottom_cagr = summary.nsmallest(10, "Close_Only_CAGR")

display(
    top_cagr[
        ["Symbol", "Close_Only_CAGR", "Annualized_Volatility",
         "Approx_Sharpe_Zero_Rf", "Max_Drawdown"]
    ].style.format({
        "Close_Only_CAGR": "{:.2%}",
        "Annualized_Volatility": "{:.2%}",
        "Approx_Sharpe_Zero_Rf": "{:.3f}",
        "Max_Drawdown": "{:.2%}"
    })
)

display(
    bottom_cagr[
        ["Symbol", "Close_Only_CAGR", "Annualized_Volatility",
         "Approx_Sharpe_Zero_Rf", "Max_Drawdown"]
    ].style.format({
        "Close_Only_CAGR": "{:.2%}",
        "Annualized_Volatility": "{:.2%}",
        "Approx_Sharpe_Zero_Rf": "{:.3f}",
        "Max_Drawdown": "{:.2%}"
    })
)


# ========================= CELL 4 =========================
import matplotlib.pyplot as plt

plt.figure(figsize=(12, 7))

plt.scatter(
    summary["Annualized_Volatility"] * 100,
    summary["Close_Only_CAGR"] * 100,
    alpha=0.75
)

# Label selected stocks
label_stocks = [
    "BAJFINANCE", "BRITANNIA", "BAJAJFINSV",
    "ASIANPAINT", "TATAMOTORS", "SESAGOA"
]

for _, row in summary[summary["Symbol"].isin(label_stocks)].iterrows():
    plt.annotate(
        row["Symbol"],
        (row["Annualized_Volatility"] * 100,
         row["Close_Only_CAGR"] * 100),
        xytext=(5, 5),
        textcoords="offset points"
    )

plt.axhline(0, linestyle="--", linewidth=1)
plt.xlabel("Annualized Volatility (%)")
plt.ylabel("Close-only CAGR (%)")
plt.title("Nifty 50 Stocks: Historical Risk vs Return (2011–2021)")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()


# ========================= CELL 5 =========================
# Top 10 stocks with the shallowest maximum drawdown

summary["Max_Drawdown_Pct"] = summary["Max_Drawdown"] * 100

display(
    summary.nsmallest(10, "Max_Drawdown")[
        [
            "Symbol",
            "Close_Only_CAGR",
            "Annualized_Volatility",
            "Max_Drawdown"
        ]
    ].style.format({
        "Close_Only_CAGR": "{:.2%}",
        "Annualized_Volatility": "{:.2%}",
        "Max_Drawdown": "{:.2%}"
    })
)


# ========================= CELL 6 =========================
# 10 stocks with the shallowest (least negative) maximum drawdowns

display(
    summary.nlargest(10, "Max_Drawdown")[
        [
            "Symbol",
            "Close_Only_CAGR",
            "Annualized_Volatility",
            "Max_Drawdown"
        ]
    ].style.format({
        "Close_Only_CAGR": "{:.2%}",
        "Annualized_Volatility": "{:.2%}",
        "Max_Drawdown": "{:.2%}"
    })
)


# ========================= CELL 7 =========================
# Plot 10 stocks with the shallowest maximum drawdowns

shallow_dd = summary.nlargest(10, "Max_Drawdown").sort_values("Max_Drawdown")

plt.figure(figsize=(12, 7))

plt.barh(
    shallow_dd["Symbol"],
    shallow_dd["Max_Drawdown"] * 100
)

plt.xlabel("Maximum Drawdown (%)")
plt.title("10 Stocks with Shallowest Maximum Drawdown (2011–2021)")
plt.grid(axis="x", alpha=0.3)
plt.tight_layout()
plt.show()


# ========================= CELL 8 =========================
# Top 10 stocks by approximate Sharpe ratio

top_sharpe = summary.nlargest(10, "Approx_Sharpe_Zero_Rf")

display(
    top_sharpe[
        [
            "Symbol",
            "Close_Only_CAGR",
            "Annualized_Volatility",
            "Approx_Sharpe_Zero_Rf",
            "Max_Drawdown"
        ]
    ].style.format({
        "Close_Only_CAGR": "{:.2%}",
        "Annualized_Volatility": "{:.2%}",
        "Approx_Sharpe_Zero_Rf": "{:.3f}",
        "Max_Drawdown": "{:.2%}"
    })
)


# ========================= CELL 9 =========================
# Save portfolio screening results

output_path = PROJECT_ROOT / "reports" / "portfolio_screening_results.xlsx"
output_path.parent.mkdir(parents=True, exist_ok=True)

with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
    summary.to_excel(writer, sheet_name="All_53_Stocks", index=False)
    top_cagr.to_excel(writer, sheet_name="Top_CAGR", index=False)
    bottom_cagr.to_excel(writer, sheet_name="Bottom_CAGR", index=False)
    shallow_dd.to_excel(writer, sheet_name="Shallow_Drawdown", index=False)
    top_sharpe.to_excel(writer, sheet_name="Top_Sharpe", index=False)

print("Saved results to:", output_path)
print("File exists:", output_path.exists())


# ========================= CELL 10 =========================
# Task 2: Portfolio selection preparation

adjusted_path = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "nifty50_adjusted_prices.csv"
)

prices = pd.read_csv(adjusted_path)

print("Adjusted price data shape:", prices.shape)
print("Columns:")
print(prices.columns.tolist())

prices.head()


# ========================= CELL 11 =========================
# Task 2: Check portfolio price data coverage

prices["Date"] = pd.to_datetime(prices["Date"])

print("Date range:")
print(prices["Date"].min(), "to", prices["Date"].max())

print("\nUnique stocks:", prices["Symbol"].nunique())

print("\nObservations per stock:")
display(
    prices.groupby("Symbol")["Date"]
    .agg(["count", "min", "max"])
    .sort_values("count")
    .head(10)
)

print("\nDuplicate Date-Symbol rows:", 
      prices.duplicated(["Date", "Symbol"]).sum())


# ========================= CELL 12 =========================
# Task 2: Identify screened stocks

selected_universe = summary["Symbol"].drop_duplicates().sort_values()

print("Screened stock count:", len(selected_universe))
print("\nScreened symbols:")
print(selected_universe.tolist())


# ========================= CELL 13 =========================
# Task 2: Check whether NIFTY 50 benchmark data is present

benchmark_candidates = [
    symbol for symbol in prices["Symbol"].unique()
    if "NIFTY" in str(symbol).upper()
]

print("Benchmark candidates:", benchmark_candidates)


# ========================= CELL 14 =========================
# Check processed data files for a benchmark dataset

processed_path = PROJECT_ROOT / "data" / "processed"

print("Files in processed data folder:")
for file in sorted(processed_path.iterdir()):
    print(file.name)


# ========================= CELL 15 =========================
# Task 2: Build daily adjusted-price matrix for the screened universe

portfolio_prices = (
    prices[
        prices["Symbol"].isin(selected_universe)
    ]
    .pivot(
        index="Date",
        columns="Symbol",
        values="Close"
    )
    .sort_index()
)

print("Price matrix shape:", portfolio_prices.shape)
print("Date range:", portfolio_prices.index.min(), "to", portfolio_prices.index.max())
print("Missing price cells:", portfolio_prices.isna().sum().sum())
print("Stocks:", portfolio_prices.shape[1])

portfolio_prices.head()


# ========================= CELL 16 =========================
# Task 2: Check stock coverage during the portfolio analysis period

analysis_prices = portfolio_prices.loc[
    "2011-01-01":"2021-04-30"
].copy()

coverage = pd.DataFrame({
    "First_Date": analysis_prices.apply(lambda col: col.first_valid_index()),
    "Last_Date": analysis_prices.apply(lambda col: col.last_valid_index()),
    "Valid_Prices": analysis_prices.count(),
    "Coverage_Pct": analysis_prices.notna().mean() * 100,
})

coverage = coverage.sort_values("Coverage_Pct")

print("Analysis price matrix shape:", analysis_prices.shape)
print("\nLowest coverage stocks:")
display(coverage.head(15).round(2))

print("\nHighest coverage stocks:")
display(coverage.tail(10).round(2))


# ========================= CELL 17 =========================
# Task 2: Check eligibility at first annual rebalance

formation_date = pd.Timestamp("2013-12-31")

formation_prices = portfolio_prices.loc[
    :"2013-12-31"
]

eligible_counts = formation_prices.notna().sum()

eligible_stocks = eligible_counts[
    eligible_counts >= 750
].sort_values(ascending=False)

print("Stocks with at least 750 valid observations:")
print("Eligible count:", len(eligible_stocks))
print(eligible_stocks.index.tolist())


# ========================= CELL 18 =========================
# Task 2: First 3-year stock selection (2011–2013)

selection_start = pd.Timestamp("2011-01-01")
formation_date = pd.Timestamp("2013-12-31")

selection_prices = portfolio_prices.loc[
    selection_start:formation_date
].copy()

metrics = []

for symbol in selection_prices.columns:
    series = selection_prices[symbol]
    valid_prices = series.dropna()

    # Eligibility checks
    coverage = series.notna().mean()

    has_start_history = (
        valid_prices.index.min()
        <= selection_start + pd.Timedelta(days=30)
    )

    has_end_history = (
        valid_prices.index.max()
        >= formation_date - pd.Timedelta(days=30)
    )

    if (
        coverage < 0.95
        or not has_start_history
        or not has_end_history
        or len(valid_prices) < 2
    ):
        continue

    # Daily returns only where consecutive prices exist
    daily_returns = series.pct_change(fill_method=None).dropna()

    if daily_returns.empty or daily_returns.std() == 0:
        continue

    # Performance metrics
    elapsed_days = (
        valid_prices.index[-1] - valid_prices.index[0]
    ).days

    cagr = (
        valid_prices.iloc[-1] / valid_prices.iloc[0]
    ) ** (365.25 / elapsed_days) - 1

    annualized_volatility = daily_returns.std() * np.sqrt(252)

    sharpe = (
        daily_returns.mean()
        / daily_returns.std()
    ) * np.sqrt(252)

    drawdown = (
        valid_prices / valid_prices.cummax() - 1
    )

    max_drawdown = drawdown.min()

    metrics.append({
        "Symbol": symbol,
        "Coverage_Pct": coverage * 100,
        "CAGR": cagr,
        "Annualized_Volatility": annualized_volatility,
        "Sharpe_Zero_Rf": sharpe,
        "Max_Drawdown": max_drawdown,
    })

selection_2013 = pd.DataFrame(metrics)

selection_2013 = selection_2013.sort_values(
    "Sharpe_Zero_Rf",
    ascending=False
).reset_index(drop=True)

print("Eligible stocks:", len(selection_2013))
print("\nTop 15 by Sharpe ratio:")

display(
    selection_2013.head(15).style.format({
        "Coverage_Pct": "{:.2f}%",
        "CAGR": "{:.2%}",
        "Annualized_Volatility": "{:.2%}",
        "Sharpe_Zero_Rf": "{:.3f}",
        "Max_Drawdown": "{:.2%}",
    })
)


# ========================= CELL 19 =========================
# Task 2: Save first portfolio selection

portfolio_2014 = selection_2013.head(10).copy()

portfolio_2014["Weight"] = 0.10
portfolio_2014["Formation_Date"] = formation_date
portfolio_2014["Holding_Period"] = "2014"

display(portfolio_2014[
    ["Symbol", "Sharpe_Zero_Rf", "Weight", "Formation_Date", "Holding_Period"]
])

portfolio_2014.to_csv(
    PROJECT_ROOT / "data" / "processed" / "portfolio_selection_2014.csv",
    index=False
)

print("Saved portfolio_selection_2014.csv")


# ========================= CELL 20 =========================
# Task 2: Evaluate the 2014 portfolio

holding_start = pd.Timestamp("2014-01-01")
holding_end = pd.Timestamp("2014-12-31")

# Get selected stock symbols and weights
weights = portfolio_2014.set_index("Symbol")["Weight"]

# Daily prices during 2014
holding_prices = portfolio_prices.loc[
    holding_start:holding_end,
    weights.index
].copy()

# Daily stock returns
stock_returns = holding_prices.pct_change(fill_method=None)

# Portfolio daily returns using fixed equal weights
portfolio_returns = stock_returns.mul(weights, axis=1).sum(
    axis=1,
    min_count=len(weights)
).dropna()

# Portfolio performance metrics
cumulative_growth = (1 + portfolio_returns).cumprod()

total_return = cumulative_growth.iloc[-1] - 1

annualized_volatility = (
    portfolio_returns.std() * np.sqrt(252)
)

sharpe_ratio = (
    portfolio_returns.mean()
    / portfolio_returns.std()
) * np.sqrt(252)

portfolio_drawdown = (
    cumulative_growth / cumulative_growth.cummax() - 1
)

max_drawdown = portfolio_drawdown.min()

print("Portfolio holding period: 2014")
print("Trading days:", len(portfolio_returns))
print(f"Total return: {total_return:.2%}")
print(f"Annualized volatility: {annualized_volatility:.2%}")
print(f"Sharpe ratio (zero risk-free rate): {sharpe_ratio:.3f}")
print(f"Maximum drawdown: {max_drawdown:.2%}")


# ========================= CELL 21 =========================
# Task 2: Generate annual portfolio selections
# Formation dates: 2014–2020
# Each selection uses the previous 3 years of data

formation_dates = pd.date_range(
    start="2014-12-31",
    end="2020-12-31",
    freq="YE"
)

print("Formation dates:")
for date in formation_dates:
    print(date.date())


# ========================= CELL 22 =========================
# Task 2: Generate annual portfolio selections

annual_selections = []
annual_selection_summaries = []

for formation_date in formation_dates:
    selection_start = formation_date - pd.DateOffset(years=3)

    selection_prices = portfolio_prices.loc[
        selection_start:formation_date
    ]

    stock_metrics = []

    for symbol in selection_prices.columns:
        series = selection_prices[symbol].dropna()

        if len(series) < 2:
            continue

        coverage = selection_prices[symbol].notna().mean()

        has_start_history = (
            series.index.min() <= selection_start + pd.Timedelta(days=30)
        )

        has_end_history = (
            series.index.max() >= formation_date - pd.Timedelta(days=30)
        )

        if coverage < 0.95 or not has_start_history or not has_end_history:
            continue

        daily_returns = series.pct_change(fill_method=None).dropna()

        if len(daily_returns) < 2 or daily_returns.std() == 0:
            continue

        elapsed_years = (
            series.index[-1] - series.index[0]
        ).days / 365.25

        if elapsed_years <= 0:
            continue

        cagr = (
            series.iloc[-1] / series.iloc[0]
        ) ** (1 / elapsed_years) - 1

        volatility = daily_returns.std() * np.sqrt(252)

        sharpe = (
            daily_returns.mean() / daily_returns.std()
        ) * np.sqrt(252)

        drawdown = (
            series / series.cummax() - 1
        ).min()

        stock_metrics.append({
            "Symbol": symbol,
            "Coverage": coverage,
            "CAGR": cagr,
            "Annualized_Volatility": volatility,
            "Sharpe_Ratio": sharpe,
            "Max_Drawdown": drawdown,
        })

    selection = pd.DataFrame(stock_metrics)

    selection = selection.sort_values(
        "Sharpe_Ratio",
        ascending=False
    ).head(10).copy()

    selection["Weight"] = 0.10
    selection["Formation_Date"] = formation_date
    selection["Holding_Period"] = str(formation_date.year + 1)

    annual_selections.append(selection)

    annual_selection_summaries.append({
        "Formation_Date": formation_date.date(),
        "Selection_Start": selection_start.date(),
        "Eligible_Stocks": len(stock_metrics),
        "Selected_Stocks": len(selection),
        "Holding_Period": formation_date.year + 1,
    })

annual_selection_summary = pd.DataFrame(
    annual_selection_summaries
)

display(annual_selection_summary)


# ========================= CELL 23 =========================
# Combine annual portfolio selections

all_annual_portfolios = pd.concat(
    annual_selections,
    ignore_index=True
)

print("Total selected stock-year rows:", len(all_annual_portfolios))
print("Unique holding periods:", all_annual_portfolios["Holding_Period"].nunique())

display(
    all_annual_portfolios[
        [
            "Formation_Date",
            "Holding_Period",
            "Symbol",
            "Weight",
            "Sharpe_Ratio",
            "CAGR",
            "Annualized_Volatility",
            "Max_Drawdown",
        ]
    ].sort_values(
        ["Holding_Period", "Sharpe_Ratio"],
        ascending=[True, False]
    )
)


# ========================= CELL 24 =========================
# Save annual portfolio selections

output_path = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "annual_portfolio_selections_2015_2021.csv"
)

all_annual_portfolios.to_csv(output_path, index=False)

print("Saved annual selections to:")
print(output_path)

print("\nRows saved:", len(all_annual_portfolios))
print("Holding periods:", sorted(
    all_annual_portfolios["Holding_Period"].unique()
))


# ========================= CELL 25 =========================
# Task 2: Check holding-period price coverage

holding_coverage = []

for year in range(2015, 2022):
    start_date = pd.Timestamp(f"{year}-01-01")
    end_date = min(
        pd.Timestamp(f"{year}-12-31"),
        portfolio_prices.index.max()
    )

    year_portfolio = all_annual_portfolios[
        all_annual_portfolios["Holding_Period"] == str(year)
    ]

    symbols = year_portfolio["Symbol"].tolist()

    year_prices = portfolio_prices.loc[
        start_date:end_date,
        symbols
    ]

    valid_return_rows = (
        year_prices.pct_change(fill_method=None)
        .notna()
        .all(axis=1)
    )

    holding_coverage.append({
        "Holding_Period": year,
        "Selected_Stocks": len(symbols),
        "Price_Rows": len(year_prices),
        "Complete_Return_Days": int(valid_return_rows.sum()),
        "Start_Date": year_prices.index.min().date()
            if len(year_prices) else None,
        "End_Date": year_prices.index.max().date()
            if len(year_prices) else None,
    })

holding_coverage_df = pd.DataFrame(holding_coverage)

display(holding_coverage_df)


# ========================= CELL 26 =========================
# Task 2: Calculate annual portfolio daily returns

annual_portfolio_returns = {}

for year in range(2015, 2022):
    start_date = pd.Timestamp(f"{year}-01-01")
    end_date = min(
        pd.Timestamp(f"{year}-12-31"),
        portfolio_prices.index.max()
    )

    year_portfolio = all_annual_portfolios[
        all_annual_portfolios["Holding_Period"] == str(year)
    ]

    symbols = year_portfolio["Symbol"].tolist()
    weights = year_portfolio.set_index("Symbol")["Weight"]

    year_prices = portfolio_prices.loc[
        start_date:end_date,
        symbols
    ].copy()

    daily_stock_returns = year_prices.pct_change(
        fill_method=None
    )

    daily_portfolio_returns = daily_stock_returns.mul(
        weights,
        axis=1
    ).sum(
        axis=1,
        min_count=len(weights)
    ).dropna()

    annual_portfolio_returns[year] = daily_portfolio_returns

    print(
        f"{year}: {len(daily_portfolio_returns)} daily returns | "
        f"{daily_portfolio_returns.index.min().date()} to "
        f"{daily_portfolio_returns.index.max().date()}"
    )


# ========================= CELL 27 =========================
# Task 2: Calculate annual portfolio performance

annual_performance = []

for year, returns in annual_portfolio_returns.items():
    growth = (1 + returns).cumprod()

    total_return = growth.iloc[-1] - 1
    annualized_volatility = returns.std() * np.sqrt(252)
    sharpe_ratio = (
        returns.mean() / returns.std()
    ) * np.sqrt(252)

    drawdown = growth / growth.cummax() - 1
    max_drawdown = drawdown.min()

    annual_performance.append({
        "Year": year,
        "Trading_Days": len(returns),
        "Total_Return": total_return,
        "Annualized_Volatility": annualized_volatility,
        "Sharpe_Ratio": sharpe_ratio,
        "Max_Drawdown": max_drawdown,
    })

annual_performance_df = pd.DataFrame(annual_performance)

display(
    annual_performance_df.style.format({
        "Total_Return": "{:.2%}",
        "Annualized_Volatility": "{:.2%}",
        "Sharpe_Ratio": "{:.3f}",
        "Max_Drawdown": "{:.2%}",
    })
)


# ========================= CELL 28 =========================
# Correct annual portfolio returns:
# include previous year's last close to capture first trading-day return

annual_portfolio_returns = {}

for year in range(2015, 2022):
    start_date = pd.Timestamp(f"{year}-01-01")
    end_date = min(
        pd.Timestamp(f"{year}-12-31"),
        portfolio_prices.index.max()
    )

    year_portfolio = all_annual_portfolios[
        all_annual_portfolios["Holding_Period"] == str(year)
    ]

    symbols = year_portfolio["Symbol"].tolist()
    weights = year_portfolio.set_index("Symbol")["Weight"]

    # Include the last available trading date before this holding year
    prior_dates = portfolio_prices.index[
        portfolio_prices.index < start_date
    ]
    prior_date = prior_dates[-1]

    year_prices = portfolio_prices.loc[
        prior_date:end_date,
        symbols
    ].copy()

    daily_stock_returns = year_prices.pct_change(
        fill_method=None
    )

    daily_portfolio_returns = daily_stock_returns.mul(
        weights,
        axis=1
    ).sum(
        axis=1,
        min_count=len(weights)
    ).dropna()

    # Keep only returns belonging to the holding year
    daily_portfolio_returns = daily_portfolio_returns.loc[
        daily_portfolio_returns.index >= start_date
    ]

    annual_portfolio_returns[year] = daily_portfolio_returns

    print(
        f"{year}: {len(daily_portfolio_returns)} returns | "
        f"{daily_portfolio_returns.index.min().date()} to "
        f"{daily_portfolio_returns.index.max().date()}"
    )


# ========================= CELL 29 =========================
# Recalculate annual performance with corrected returns

annual_performance = []

for year, returns in annual_portfolio_returns.items():
    growth = (1 + returns).cumprod()

    total_return = growth.iloc[-1] - 1
    annualized_volatility = returns.std() * np.sqrt(252)
    sharpe_ratio = (
        returns.mean() / returns.std()
    ) * np.sqrt(252)

    drawdown = growth / growth.cummax() - 1
    max_drawdown = drawdown.min()

    annual_performance.append({
        "Year": year,
        "Trading_Days": len(returns),
        "Total_Return": total_return,
        "Annualized_Volatility": annualized_volatility,
        "Sharpe_Ratio": sharpe_ratio,
        "Max_Drawdown": max_drawdown,
    })

annual_performance_df = pd.DataFrame(annual_performance)

display(
    annual_performance_df.style.format({
        "Total_Return": "{:.2%}",
        "Annualized_Volatility": "{:.2%}",
        "Sharpe_Ratio": "{:.3f}",
        "Max_Drawdown": "{:.2%}",
    })
)


# ========================= CELL 30 =========================
# Task 2: Combine annual portfolio returns

combined_portfolio_returns = pd.concat(
    annual_portfolio_returns.values()
).sort_index()

combined_portfolio_returns.index = pd.to_datetime(
    combined_portfolio_returns.index
)

print("Index type:", type(combined_portfolio_returns.index))
print("Total daily returns:", len(combined_portfolio_returns))
print("Start date:", combined_portfolio_returns.index.min().date())
print("End date:", combined_portfolio_returns.index.max().date())
print("Missing returns:", combined_portfolio_returns.isna().sum())

display(combined_portfolio_returns.head())
display(combined_portfolio_returns.tail())


# ========================= CELL 31 =========================
# Task 2: Full-period portfolio performance

returns = combined_portfolio_returns

growth = (1 + returns).cumprod()

total_return = growth.iloc[-1] - 1

elapsed_years = (
    returns.index[-1] - returns.index[0]
).days / 365.25

cagr = (1 + total_return) ** (1 / elapsed_years) - 1

annualized_volatility = returns.std() * np.sqrt(252)

sharpe_ratio = (
    returns.mean() / returns.std()
) * np.sqrt(252)

drawdown = growth / growth.cummax() - 1
max_drawdown = drawdown.min()

print("Backtest period:", returns.index.min().date(), "to", returns.index.max().date())
print("Trading days:", len(returns))
print(f"Total compounded return: {total_return:.2%}")
print(f"CAGR: {cagr:.2%}")
print(f"Annualized volatility: {annualized_volatility:.2%}")
print(f"Sharpe ratio (zero risk-free rate): {sharpe_ratio:.3f}")
print(f"Maximum drawdown: {max_drawdown:.2%}")


# ========================= CELL 32 =========================
# Task 2: Save portfolio backtest results

results_dir = PROJECT_ROOT / "data" / "processed"
results_dir.mkdir(parents=True, exist_ok=True)

# Save full-period summary
full_period_summary = pd.DataFrame([{
    "Start_Date": returns.index.min().date(),
    "End_Date": returns.index.max().date(),
    "Trading_Days": len(returns),
    "Total_Return": total_return,
    "CAGR": cagr,
    "Annualized_Volatility": annualized_volatility,
    "Sharpe_Ratio": sharpe_ratio,
    "Max_Drawdown": max_drawdown,
}])

full_period_summary.to_csv(
    results_dir / "portfolio_backtest_full_period_summary.csv",
    index=False
)

# Save annual performance
annual_performance_df.to_csv(
    results_dir / "portfolio_backtest_annual_performance.csv",
    index=False
)

# Save daily return series
combined_portfolio_returns.rename(
    "Portfolio_Daily_Return"
).to_csv(
    results_dir / "portfolio_backtest_daily_returns.csv",
    index_label="Date"
)

print("Saved backtest files:")
print(results_dir / "portfolio_backtest_full_period_summary.csv")
print(results_dir / "portfolio_backtest_annual_performance.csv")
print(results_dir / "portfolio_backtest_daily_returns.csv")


# ========================= CELL 33 =========================
from pathlib import Path

benchmark_dir = Path("../data/raw/benchmark")

files = sorted(benchmark_dir.glob("*.csv"))

print(f"CSV files found: {len(files)}")
for file in files:
    print(file.name)


# ========================= CELL 34 =========================
import pandas as pd
from pathlib import Path

benchmark_dir = Path("../data/raw/benchmark")

price_file = next(benchmark_dir.glob("*Historical_PR_01012011*"))
tri_file = next(benchmark_dir.glob("*Historical_TR_01012011*"))

price_sample = pd.read_csv(price_file)
tri_sample = pd.read_csv(tri_file)

print("PRICE INDEX COLUMNS:")
print(price_sample.columns.tolist())
display(price_sample.head(3))

print("\nTRI COLUMNS:")
print(tri_sample.columns.tolist())
display(tri_sample.head(3))


# ========================= CELL 35 =========================
import pandas as pd
from pathlib import Path

benchmark_dir = Path("../data/raw/benchmark")

# ---------- NIFTY 50 Price Index ----------
price_files = sorted(benchmark_dir.glob("*Historical_PR_*.csv"))

price_frames = []

for file in price_files:
    df = pd.read_csv(file)
    df["Date"] = pd.to_datetime(df["Date"], format="%d %b %Y")

    price_frames.append(
        df[["Date", "Close"]].rename(
            columns={"Close": "NIFTY50_PR"}
        )
    )

nifty_pr = pd.concat(price_frames, ignore_index=True)
nifty_pr = nifty_pr.drop_duplicates(subset="Date")
nifty_pr = nifty_pr.sort_values("Date").reset_index(drop=True)


# ---------- NIFTY 50 Total Return Index ----------
tri_files = sorted(benchmark_dir.glob("*Historical_TR_*.csv"))

tri_frames = []

for file in tri_files:
    df = pd.read_csv(file)
    df["Date"] = pd.to_datetime(df["Date"], format="%d %b %Y")

    tri_frames.append(
        df[["Date", "Total Returns Index"]].rename(
            columns={"Total Returns Index": "NIFTY50_TRI"}
        )
    )

nifty_tri = pd.concat(tri_frames, ignore_index=True)
nifty_tri = nifty_tri.drop_duplicates(subset="Date")
nifty_tri = nifty_tri.sort_values("Date").reset_index(drop=True)


# ---------- Merge and validate ----------
nifty_benchmark = nifty_pr.merge(
    nifty_tri,
    on="Date",
    how="inner"
)

print("Price index rows:", len(nifty_pr))
print("TRI rows:", len(nifty_tri))
print("Merged rows:", len(nifty_benchmark))

print("\nDate range:")
print(nifty_benchmark["Date"].min(), "to", nifty_benchmark["Date"].max())

print("\nMissing values:")
print(nifty_benchmark.isna().sum())

print("\nDuplicate dates:", nifty_benchmark["Date"].duplicated().sum())

display(nifty_benchmark.head())
display(nifty_benchmark.tail())


# ========================= CELL 36 =========================
from pathlib import Path
import pandas as pd

returns_file = Path("../data/processed/portfolio_backtest_daily_returns.csv")

portfolio_returns_check = pd.read_csv(returns_file)

print("Columns:")
print(portfolio_returns_check.columns.tolist())

print("\nShape:")
print(portfolio_returns_check.shape)

display(portfolio_returns_check.head())
display(portfolio_returns_check.tail())


# ========================= CELL 37 =========================
import pandas as pd
from pathlib import Path

# Load portfolio returns
portfolio_returns = pd.read_csv(
    "../data/processed/portfolio_backtest_daily_returns.csv",
    parse_dates=["Date"]
)

# Ensure benchmark date format
nifty_benchmark["Date"] = pd.to_datetime(nifty_benchmark["Date"])

# Calculate benchmark daily returns
nifty_benchmark = nifty_benchmark.sort_values("Date").copy()

nifty_benchmark["NIFTY50_PR_Daily_Return"] = (
    nifty_benchmark["NIFTY50_PR"].pct_change()
)

nifty_benchmark["NIFTY50_TRI_Daily_Return"] = (
    nifty_benchmark["NIFTY50_TRI"].pct_change()
)

# Merge portfolio and benchmark returns by trading date
comparison = portfolio_returns.merge(
    nifty_benchmark[
        [
            "Date",
            "NIFTY50_PR_Daily_Return",
            "NIFTY50_TRI_Daily_Return"
        ]
    ],
    on="Date",
    how="inner"
)

print("Portfolio return rows:", len(portfolio_returns))
print("Matched benchmark dates:", len(comparison))
print("Comparison date range:", comparison["Date"].min(), "to", comparison["Date"].max())

print("\nMissing values:")
print(comparison.isna().sum())

display(comparison.head())
display(comparison.tail())


# ========================= CELL 38 =========================
import numpy as np
import pandas as pd

RETURN_COLS = {
    "Portfolio": "Portfolio_Daily_Return",
    "NIFTY 50 Price Index": "NIFTY50_PR_Daily_Return",
    "NIFTY 50 TRI": "NIFTY50_TRI_Daily_Return",
}

TRADING_DAYS = 252


def calculate_metrics(returns):
    returns = returns.dropna()

    equity = (1 + returns).cumprod()
    total_return = equity.iloc[-1] - 1

    # Calendar-time CAGR
    if "Date" in comparison.columns:
        dates = pd.to_datetime(
            comparison.loc[returns.index, "Date"],
            errors="coerce"
        )
    else:
        dates = pd.to_datetime(returns.index, errors="coerce")

    valid_dates = dates.dropna()

    years = (
        (valid_dates.max() - valid_dates.min()).days / 365.25
    )

    cagr = (
        equity.iloc[-1] ** (1 / years) - 1
        if years > 0
        else np.nan
    )

    # Keep standard trading-day annualization for risk metrics
    annualized_volatility = (
        returns.std(ddof=1) * np.sqrt(TRADING_DAYS)
    )

    sharpe = (
        returns.mean() / returns.std(ddof=1) * np.sqrt(TRADING_DAYS)
        if returns.std(ddof=1) != 0
        else np.nan
    )

    running_peak = equity.cummax()
    drawdown = equity / running_peak - 1
    max_drawdown = drawdown.min()

    return {
        "Total Return": total_return,
        "CAGR": cagr,
        "Annualized Volatility": annualized_volatility,
        "Sharpe Ratio (rf=0)": sharpe,
        "Maximum Drawdown": max_drawdown,
    }


metrics = {}

for name, column in RETURN_COLS.items():
    metrics[name] = calculate_metrics(comparison[column])

benchmark_comparison = pd.DataFrame(metrics).T

display(
    benchmark_comparison.style.format({
        "Total Return": "{:.2%}",
        "CAGR": "{:.2%}",
        "Annualized Volatility": "{:.2%}",
        "Sharpe Ratio (rf=0)": "{:.3f}",
        "Maximum Drawdown": "{:.2%}",
    })
)


# ========================= CELL 39 =========================
start_date = comparison["Date"].min()
end_date = comparison["Date"].max()

elapsed_years = (end_date - start_date).days / 365.25

print("Elapsed calendar years:", round(elapsed_years, 4))

for name, column in RETURN_COLS.items():
    total_return = (1 + comparison[column]).prod() - 1
    cagr = (1 + total_return) ** (1 / elapsed_years) - 1

    print(f"{name}:")
    print(f"  Total return: {total_return:.2%}")
    print(f"  Calendar CAGR: {cagr:.2%}")


# ========================= CELL 40 =========================
from pathlib import Path

output_dir = Path("../data/processed")
output_dir.mkdir(parents=True, exist_ok=True)

benchmark_comparison.to_csv(
    output_dir / "portfolio_vs_nifty50_benchmark_comparison.csv",
    index=True
)

print("Saved benchmark comparison:")
print(output_dir / "portfolio_vs_nifty50_benchmark_comparison.csv")


# ========================= CELL 41 =========================
from pathlib import Path

output_dir = Path("../data/processed")
output_dir.mkdir(parents=True, exist_ok=True)

daily_comparison_file = (
    output_dir / "portfolio_vs_nifty50_daily_returns.csv"
)

comparison.to_csv(daily_comparison_file, index=False)

print("Saved:", daily_comparison_file)
print("Rows:", len(comparison))


# ========================= CELL 42 =========================
import matplotlib.pyplot as plt
from pathlib import Path

# Build growth of ₹100 from daily returns
equity_curves = comparison[["Date"]].copy()

equity_curves["Portfolio"] = (
    100 * (1 + comparison["Portfolio_Daily_Return"]).cumprod()
)

equity_curves["NIFTY 50 Price Index"] = (
    100 * (1 + comparison["NIFTY50_PR_Daily_Return"]).cumprod()
)

equity_curves["NIFTY 50 TRI"] = (
    100 * (1 + comparison["NIFTY50_TRI_Daily_Return"]).cumprod()
)

# Plot
plt.figure(figsize=(14, 7))

for column in [
    "Portfolio",
    "NIFTY 50 Price Index",
    "NIFTY 50 TRI"
]:
    plt.plot(
        equity_curves["Date"],
        equity_curves[column],
        label=column,
        linewidth=2
    )

plt.title("Portfolio vs NIFTY 50 — Growth of ₹100")
plt.xlabel("Date")
plt.ylabel("Portfolio Value (₹)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# Save chart for project report/dashboard
figure_dir = Path("../reports/figures")
figure_dir.mkdir(parents=True, exist_ok=True)

plt.figure(figsize=(14, 7))

for column in [
    "Portfolio",
    "NIFTY 50 Price Index",
    "NIFTY 50 TRI"
]:
    plt.plot(
        equity_curves["Date"],
        equity_curves[column],
        label=column,
        linewidth=2
    )

plt.title("Portfolio vs NIFTY 50 — Growth of ₹100")
plt.xlabel("Date")
plt.ylabel("Portfolio Value (₹)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(
    figure_dir / "portfolio_vs_nifty50_growth.png",
    dpi=300,
    bbox_inches="tight"
)

print("Chart saved to:", figure_dir / "portfolio_vs_nifty50_growth.png")


# ========================= CELL 44 =========================
from pathlib import Path

project_root = Path("..")

required_outputs = [
    "data/processed/portfolio_backtest_full_period_summary.csv",
    "data/processed/portfolio_backtest_annual_performance.csv",
    "data/processed/portfolio_backtest_daily_returns.csv",
    "data/processed/annual_portfolio_selections_2015_2021.csv",
    "data/processed/portfolio_vs_nifty50_benchmark_comparison.csv",
    "data/processed/portfolio_vs_nifty50_daily_returns.csv",
    "reports/figures/portfolio_vs_nifty50_growth.png",
]

print("TASK 2 OUTPUT AUDIT")
print("=" * 50)

all_present = True

for relative_path in required_outputs:
    path = project_root / relative_path
    exists = path.exists()

    print(f"{'OK' if exists else 'MISSING'}: {relative_path}")

    if not exists:
        all_present = False

print("=" * 50)
print("All required outputs present:", all_present)


# ========================= CELL 45 =========================
from pathlib import Path
import pandas as pd

DATA_FILE = Path("../data/processed/nifty50_adjusted_prices.csv")

df = pd.read_csv(DATA_FILE)

print("DATASET SHAPE:", df.shape)

print("\nCOLUMN NAMES:")
print(df.columns.tolist())

print("\nDATA TYPES:")
display(df.dtypes.to_frame("Data Type"))

print("\nDATE RANGE:")
print(df["Date"].min(), "to", df["Date"].max())

print("\nSAMPLE DATA:")
display(df.head())


# ========================= CELL 46 =========================
# TASK 1 — DATA QUALITY AUDIT

df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

print("TOTAL ROWS:", len(df))
print("UNIQUE STOCKS:", df["Symbol"].nunique())
print("UNIQUE DATES:", df["Date"].nunique())

print("\nDUPLICATE DATE-SYMBOL RECORDS:")
print(df.duplicated(subset=["Date", "Symbol"]).sum())

print("\nMISSING VALUES:")
display(
    df.isnull().sum()
    .sort_values(ascending=False)
    .to_frame("Missing Values")
)

print("\nSTOCK COVERAGE:")
stock_coverage = (
    df.groupby("Symbol")
    .agg(
        First_Date=("Date", "min"),
        Last_Date=("Date", "max"),
        Trading_Records=("Date", "count"),
        Missing_Close=("Close", lambda x: x.isna().sum())
    )
    .sort_values("Trading_Records", ascending=False)
)

display(stock_coverage)

print("\nSERIES DISTRIBUTION:")
display(df["Series"].value_counts(dropna=False))


# ========================= CELL 47 =========================
# TASK 1 — HISTORICAL STOCK UNIVERSE ANALYSIS

df["Year"] = df["Date"].dt.year

yearly_stock_coverage = (
    df.groupby("Year")
    .agg(
        Unique_Stocks=("Symbol", "nunique"),
        Trading_Records=("Symbol", "count"),
        Unique_Dates=("Date", "nunique")
    )
    .reset_index()
)

display(yearly_stock_coverage)

print("\nSTOCK UNIVERSE SUMMARY")

print(
    "Minimum stocks in a year:",
    yearly_stock_coverage["Unique_Stocks"].min()
)

print(
    "Maximum stocks in a year:",
    yearly_stock_coverage["Unique_Stocks"].max()
)

print(
    "Average stocks per year:",
    round(yearly_stock_coverage["Unique_Stocks"].mean(), 2)
)


# ========================= CELL 48 =========================
# TASK 1 — DAILY RETURNS AND HISTORICAL VOLATILITY

import numpy as np
import pandas as pd

analysis_df = df.copy()

analysis_df["Date"] = pd.to_datetime(analysis_df["Date"])

analysis_df = analysis_df.sort_values(
    ["Symbol", "Date"]
).reset_index(drop=True)

# Daily percentage returns
analysis_df["Daily_Return"] = (
    analysis_df.groupby("Symbol")["Close"]
    .pct_change()
)

# Daily logarithmic returns
analysis_df["Log_Return"] = np.log(
    analysis_df["Close"]
    / analysis_df.groupby("Symbol")["Close"].shift(1)
)

# Rolling annualized volatility
analysis_df["Volatility_20D"] = (
    analysis_df.groupby("Symbol")["Log_Return"]
    .transform(
        lambda x: x.rolling(20, min_periods=20).std()
        * np.sqrt(252)
    )
)

analysis_df["Volatility_60D"] = (
    analysis_df.groupby("Symbol")["Log_Return"]
    .transform(
        lambda x: x.rolling(60, min_periods=60).std()
        * np.sqrt(252)
    )
)

print("ANALYSIS DATASET SHAPE:", analysis_df.shape)

print("\nRETURN AND VOLATILITY SUMMARY:")

display(
    analysis_df[
        [
            "Daily_Return",
            "Log_Return",
            "Volatility_20D",
            "Volatility_60D"
        ]
    ].describe()
)

print("\nSAMPLE RECORDS:")

display(
    analysis_df[
        [
            "Date",
            "Symbol",
            "Close",
            "Daily_Return",
            "Log_Return",
            "Volatility_20D",
            "Volatility_60D"
        ]
    ].tail(15)
)


# ========================= CELL 49 =========================
# TASK 1 — EXTREME RETURN INVESTIGATION

extreme_returns = (
    analysis_df
    .assign(
        Previous_Close=analysis_df.groupby("Symbol")["Close"].shift(1)
    )
    .assign(
        Close_Ratio=lambda x: (
            x["Close"] / x["Previous_Close"]
        )
    )
)

extreme_events = (
    extreme_returns[
        extreme_returns["Daily_Return"].abs() > 0.15
    ][
        [
            "Date",
            "Symbol",
            "Previous_Close",
            "Prev Close",
            "Open",
            "High",
            "Low",
            "Close",
            "Daily_Return",
            "Log_Return",
            "Close_Ratio",
            "Volatility_20D"
        ]
    ]
    .sort_values("Daily_Return")
)

print("EXTREME EVENTS:", len(extreme_events))

print("\nLARGEST LOSSES:")
display(extreme_events.head(20))

print("\nLARGEST GAINS:")
display(extreme_events.tail(20).sort_values(
    "Daily_Return",
    ascending=False
))


# ========================= CELL 50 =========================
# TASK 1 — EXTREME EVENT PRICE DISCONTINUITY AUDIT

extreme_audit = analysis_df.copy()

extreme_audit["Previous_Close"] = (
    extreme_audit.groupby("Symbol")["Close"].shift(1)
)

extreme_audit["Previous_Date"] = (
    extreme_audit.groupby("Symbol")["Date"].shift(1)
)

extreme_audit["Trading_Gap_Days"] = (
    extreme_audit["Date"] - extreme_audit["Previous_Date"]
).dt.days

extreme_audit["Opening_Gap_Pct"] = (
    extreme_audit["Open"] / extreme_audit["Previous_Close"] - 1
) * 100

extreme_audit["High_Low_Range_Pct"] = (
    extreme_audit["High"] / extreme_audit["Low"] - 1
) * 100

extreme_audit["Source_Prev_Close_Diff_Pct"] = (
    extreme_audit["Prev Close"] /
    extreme_audit["Previous_Close"] - 1
) * 100

extreme_audit = extreme_audit[
    extreme_audit["Daily_Return"].abs() > 0.15
].copy()

extreme_audit = extreme_audit.sort_values(
    "Daily_Return",
    key=lambda x: x.abs(),
    ascending=False
)

audit_columns = [
    "Date",
    "Previous_Date",
    "Trading_Gap_Days",
    "Symbol",
    "Previous_Close",
    "Prev Close",
    "Open",
    "High",
    "Low",
    "Close",
    "Daily_Return",
    "Opening_Gap_Pct",
    "High_Low_Range_Pct",
    "Source_Prev_Close_Diff_Pct"
]

display(extreme_audit[audit_columns].head(30))


# ========================= CELL 51 =========================
# TASK 1 — CORPORATE ACTION AUDIT FILE INSPECTION

from pathlib import Path
import pandas as pd

files_to_check = [
    Path("data/processed/corporate_action_events.csv"),
    Path("data/processed/corporate_action_adjustment_audit.csv")
]

for file_path in files_to_check:
    print("\n" + "=" * 70)
    print("FILE:", file_path)
    print("=" * 70)

    if file_path.exists():
        audit_df = pd.read_csv(file_path)

        print("Shape:", audit_df.shape)
        print("Columns:", audit_df.columns.tolist())

        display(audit_df.head(10))
    else:
        print("FILE NOT FOUND")


# ========================= CELL 52 =========================
# LOCATE PROJECT AND CORPORATE ACTION FILES

from pathlib import Path

print("CURRENT WORKING DIRECTORY:")
print(Path.cwd())

print("\nFILES IN CURRENT DIRECTORY:")
for item in Path.cwd().iterdir():
    print(item.name)

print("\nSEARCHING FOR CORPORATE ACTION FILES:")

search_root = Path.cwd()

matches = list(search_root.rglob("*corporate*action*"))

if matches:
    for path in matches:
        print(path.resolve())
else:
    print("No matching files found under current directory.")


# ========================= CELL 53 =========================
# CHECK CORPORATE ACTION FILES FROM PROJECT ROOT

from pathlib import Path

project_root = Path.cwd().parent
processed_dir = project_root / "data" / "processed"

print("PROJECT ROOT:", project_root)
print("PROCESSED DIRECTORY:", processed_dir)
print("DIRECTORY EXISTS:", processed_dir.exists())

if processed_dir.exists():
    print("\nCORPORATE ACTION FILES:")

    matches = list(processed_dir.glob("*corporate*action*"))

    if matches:
        for path in matches:
            print(path.name, "|", path.stat().st_size, "bytes")
    else:
        print("No corporate-action files found.")

    print("\nOTHER PROCESSED FILES:")
    for path in sorted(processed_dir.iterdir()):
        if path.is_file():
            print(path.name)


# ========================= CELL 54 =========================
# TASK 1 — REVIEW EXISTING PRICE AND CORPORATE ACTION AUDITS

from pathlib import Path
import pandas as pd

project_root = Path.cwd().parent
processed_dir = project_root / "data" / "processed"

files_to_inspect = [
    "corporate_action_events.csv",
    "corporate_action_adjustment_audit.csv",
    "price_scale_discontinuity_candidates.csv",
    "adjusted_price_anomalies.csv",
    "history_gap_audit.csv",
    "event_review.csv"
]

for filename in files_to_inspect:

    file_path = processed_dir / filename

    print("\n" + "=" * 85)
    print("FILE:", filename)
    print("=" * 85)

    if not file_path.exists():
        print("File not found")
        continue

    temp_df = pd.read_csv(file_path)

    print("Shape:", temp_df.shape)
    print("Columns:", temp_df.columns.tolist())

    display(temp_df.head(5))


# ========================= CELL 55 =========================
# TASK 1 — MATCH EXTREME EVENTS AGAINST EXISTING AUDITS

import pandas as pd
from pathlib import Path

processed_dir = Path.cwd().parent / "data" / "processed"

# Load existing audit files
event_review = pd.read_csv(
    processed_dir / "event_review.csv"
)

corporate_audit = pd.read_csv(
    processed_dir / "corporate_action_adjustment_audit.csv"
)

corporate_events = pd.read_csv(
    processed_dir / "corporate_action_events.csv"
)

# Create matching keys
def make_event_key(data):
    return (
        pd.to_datetime(data["Date"]).dt.strftime("%Y-%m-%d")
        + "|"
        + data["Symbol"].astype(str)
    )

# Start from the 342 extreme events already identified
extreme_match = extreme_audit.copy()

extreme_match["Event_Key"] = make_event_key(extreme_match)
event_review["Event_Key"] = make_event_key(event_review)
corporate_audit["Event_Key"] = make_event_key(corporate_audit)
corporate_events["Event_Key"] = make_event_key(corporate_events)

# Attach existing review information
extreme_match = extreme_match.merge(
    event_review[
        [
            "Event_Key",
            "Possible_Adjustment_Class",
            "Verification_Status",
            "Review_Notes"
        ]
    ],
    on="Event_Key",
    how="left"
)

# Attach adjustment audit information
extreme_match = extreme_match.merge(
    corporate_audit[
        [
            "Event_Key",
            "Factor",
            "Rows_Adjusted",
            "Status"
        ]
    ],
    on="Event_Key",
    how="left"
)

# Attach registered corporate-action information
extreme_match = extreme_match.merge(
    corporate_events[
        [
            "Event_Key",
            "Action",
            "Verification"
        ]
    ],
    on="Event_Key",
    how="left"
)

print("TOTAL EXTREME EVENTS:", len(extreme_match))

print("\nMATCHING SUMMARY:")
print(
    extreme_match[
        [
            "Verification_Status",
            "Status"
        ]
    ].fillna("No matching record").value_counts()
)

print("\nEXTREME EVENTS WITH EXISTING AUDIT INFORMATION:")

display(
    extreme_match[
        [
            "Date",
            "Symbol",
            "Daily_Return",
            "Possible_Adjustment_Class",
            "Verification_Status",
            "Factor",
            "Rows_Adjusted",
            "Status",
            "Action",
            "Verification"
        ]
    ].sort_values(
        "Daily_Return",
        key=lambda x: x.abs(),
        ascending=False
    ).head(40)
)


# ========================= CELL 56 =========================
# TASK 1 — FULL CORPORATE ACTION ADJUSTMENT AUDIT

from pathlib import Path
import pandas as pd

processed_dir = Path.cwd().parent / "data" / "processed"

adjustment_audit = pd.read_csv(
    processed_dir / "corporate_action_adjustment_audit.csv"
)

corporate_events = pd.read_csv(
    processed_dir / "corporate_action_events.csv"
)

print("TOTAL ADJUSTMENT RECORDS:", len(adjustment_audit))

print("\nADJUSTMENT STATUS DISTRIBUTION:")
display(
    adjustment_audit["Status"]
    .value_counts(dropna=False)
    .to_frame("Count")
)

print("\nVERIFICATION DISTRIBUTION:")
display(
    adjustment_audit["Verification"]
    .value_counts(dropna=False)
    .to_frame("Count")
)

print("\nFULL ADJUSTMENT AUDIT:")
display(
    adjustment_audit.sort_values(
        ["Date", "Symbol"]
    ).reset_index(drop=True)
)

print("\nFULL CORPORATE ACTION REGISTER:")
display(
    corporate_events.sort_values(
        ["Date", "Symbol"]
    ).reset_index(drop=True)
)


# ========================= CELL 57 =========================
# TASK 1 — PROVISIONAL CORPORATE ACTION PRICE VALIDATION

import pandas as pd
from pathlib import Path

processed_dir = Path.cwd().parent / "data" / "processed"

adjustment_audit = pd.read_csv(
    processed_dir / "corporate_action_adjustment_audit.csv"
)

provisional_events = adjustment_audit[
    adjustment_audit["Verification"].str.contains(
        "Provisional",
        case=False,
        na=False
    )
].copy()

price_data = pd.read_csv(
    processed_dir / "nifty50_adjusted_prices.csv"
)

price_data["Date"] = pd.to_datetime(price_data["Date"])

print("PROVISIONAL EVENTS:", len(provisional_events))

for _, event in provisional_events.iterrows():

    event_date = pd.to_datetime(event["Date"])
    symbol = event["Symbol"]

    stock_data = price_data[
        price_data["Symbol"] == symbol
    ].sort_values("Date")

    surrounding = stock_data[
        (stock_data["Date"] >= event_date - pd.Timedelta(days=5))
        & (stock_data["Date"] <= event_date + pd.Timedelta(days=5))
    ][
        ["Date", "Symbol", "Prev Close", "Open", "High", "Low", "Close"]
    ]

    print("\n" + "=" * 75)
    print(
        f"{symbol} | {event_date.date()} | "
        f"Factor: {event['Factor']}"
    )
    display(surrounding)


# ========================= CELL 58 =========================
# TASK 1 — ORIGINAL VS ADJUSTED PRICE COMPARISON

from pathlib import Path
import pandas as pd

processed_dir = Path.cwd().parent / "data" / "processed"

original_df = pd.read_csv(
    processed_dir / "nifty50_cleaned.csv"
)

adjusted_df = pd.read_csv(
    processed_dir / "nifty50_adjusted_prices.csv"
)

original_df["Date"] = pd.to_datetime(original_df["Date"])
adjusted_df["Date"] = pd.to_datetime(adjusted_df["Date"])

adjustment_audit = pd.read_csv(
    processed_dir / "corporate_action_adjustment_audit.csv"
)

provisional_events = adjustment_audit[
    adjustment_audit["Verification"].str.contains(
        "Provisional",
        case=False,
        na=False
    )
]

for _, event in provisional_events.iterrows():

    event_date = pd.to_datetime(event["Date"])
    symbol = event["Symbol"]

    original_window = original_df[
        (original_df["Symbol"] == symbol)
        & (original_df["Date"] >= event_date - pd.Timedelta(days=5))
        & (original_df["Date"] <= event_date + pd.Timedelta(days=5))
    ][["Date", "Close"]].rename(
        columns={"Close": "Original_Close"}
    )

    adjusted_window = adjusted_df[
        (adjusted_df["Symbol"] == symbol)
        & (adjusted_df["Date"] >= event_date - pd.Timedelta(days=5))
        & (adjusted_df["Date"] <= event_date + pd.Timedelta(days=5))
    ][["Date", "Close"]].rename(
        columns={"Close": "Adjusted_Close"}
    )

    comparison = original_window.merge(
        adjusted_window,
        on="Date",
        how="outer"
    ).sort_values("Date")

    print("\n" + "=" * 75)
    print(
        f"{symbol} | {event_date.date()} | "
        f"Registered factor: {event['Factor']}"
    )

    display(comparison)


# ========================= CELL 59 =========================
# TASK 1 — RECONSTRUCT PRICE ADJUSTMENT RATIOS

import pandas as pd
import numpy as np
from pathlib import Path

processed_dir = Path.cwd().parent / "data" / "processed"

original_df = pd.read_csv(
    processed_dir / "nifty50_cleaned.csv"
)

adjusted_df = pd.read_csv(
    processed_dir / "nifty50_adjusted_prices.csv"
)

for data in [original_df, adjusted_df]:
    data["Date"] = pd.to_datetime(data["Date"])

comparison = original_df[
    ["Date", "Symbol", "Close"]
].merge(
    adjusted_df[["Date", "Symbol", "Close"]],
    on=["Date", "Symbol"],
    suffixes=("_Original", "_Adjusted"),
    validate="one_to_one"
)

comparison["Adjustment_Ratio"] = (
    comparison["Close_Original"]
    / comparison["Close_Adjusted"]
)

print("COMPARISON SHAPE:", comparison.shape)

print("\nADJUSTMENT RATIO DISTRIBUTION:")
display(
    comparison["Adjustment_Ratio"]
    .round(6)
    .value_counts()
    .head(20)
    .to_frame("Number_of_Rows")
)

print("\nADJUSTMENT RATIOS BY STOCK:")
ratio_summary = (
    comparison.groupby("Symbol")["Adjustment_Ratio"]
    .agg(
        Min_Ratio="min",
        Max_Ratio="max",
        Unique_Ratios="nunique",
        Median_Ratio="median"
    )
    .sort_values("Unique_Ratios", ascending=False)
)

display(ratio_summary.head(20))

print("\nSAMPLE OF CHANGING ADJUSTMENT RATIOS:")

comparison = comparison.sort_values(
    ["Symbol", "Date"]
)

comparison["Previous_Ratio"] = (
    comparison.groupby("Symbol")["Adjustment_Ratio"].shift(1)
)

changing_ratios = comparison[
    comparison["Previous_Ratio"].notna()
    & ~np.isclose(
        comparison["Adjustment_Ratio"],
        comparison["Previous_Ratio"],
        rtol=1e-6,
        atol=1e-8
    )
]

display(
    changing_ratios[
        [
            "Date",
            "Symbol",
            "Close_Original",
            "Close_Adjusted",
            "Previous_Ratio",
            "Adjustment_Ratio"
        ]
    ].head(40)
)


# ========================= CELL 60 =========================
# TASK 1 — VALIDATE ALL CORPORATE ACTION ADJUSTMENT FACTORS

import numpy as np
import pandas as pd
from pathlib import Path

processed_dir = Path.cwd().parent / "data" / "processed"

# Use the comparison dataset created in the previous step
ratio_data = comparison.copy()

ratio_data = ratio_data.sort_values(
    ["Symbol", "Date"]
).reset_index(drop=True)

# Previous observed adjustment ratio for each stock
ratio_data["Previous_Ratio"] = (
    ratio_data.groupby("Symbol")["Adjustment_Ratio"].shift(1)
)

# Load registered adjustment events
audit = pd.read_csv(
    processed_dir / "corporate_action_adjustment_audit.csv"
)

audit["Date"] = pd.to_datetime(audit["Date"])

# Match each event to its observed price adjustment transition
validation = audit.merge(
    ratio_data[
        ["Date", "Symbol", "Adjustment_Ratio", "Previous_Ratio"]
    ],
    on=["Date", "Symbol"],
    how="left"
)

validation["Observed_Factor"] = (
    validation["Previous_Ratio"]
    / validation["Adjustment_Ratio"]
)

validation["Factor_Difference"] = (
    validation["Observed_Factor"] - validation["Factor"]
)

validation["Factor_Match"] = np.isclose(
    validation["Observed_Factor"],
    validation["Factor"],
    rtol=1e-5,
    atol=1e-5
)

print("TOTAL REGISTERED EVENTS:", len(validation))
print("\nFACTOR VALIDATION SUMMARY:")

display(
    validation["Factor_Match"]
    .value_counts(dropna=False)
    .rename(index={True: "Match", False: "Mismatch"})
    .to_frame("Count")
)

print("\nCOMPLETE VALIDATION RESULTS:")

display(
    validation[
        [
            "Date",
            "Symbol",
            "Factor",
            "Previous_Ratio",
            "Adjustment_Ratio",
            "Observed_Factor",
            "Factor_Match",
            "Verification"
        ]
    ].sort_values(["Factor_Match", "Date"])
)


# ========================= CELL 61 =========================
# TASK 1 — HISTORICAL EXTREME EVENTS NOT IN CORPORATE ACTION REGISTER

from pathlib import Path
import pandas as pd
import numpy as np

processed_dir = Path.cwd().parent / "data" / "processed"

# Load corporate-action register
corporate_events = pd.read_csv(
    processed_dir / "corporate_action_events.csv"
)

corporate_events["Date"] = pd.to_datetime(
    corporate_events["Date"]
)

# Start with previously identified extreme events
historical_candidates = extreme_audit.copy()

historical_candidates["Date"] = pd.to_datetime(
    historical_candidates["Date"]
)

# Exclude exact registered corporate-action dates
registered_keys = set(
    zip(
        corporate_events["Date"],
        corporate_events["Symbol"]
    )
)

historical_candidates["Registered_Event"] = [
    (date, symbol) in registered_keys
    for date, symbol in zip(
        historical_candidates["Date"],
        historical_candidates["Symbol"]
    )
]

historical_candidates = historical_candidates[
    ~historical_candidates["Registered_Event"]
].copy()

# Attach original-to-adjusted price ratios
historical_candidates = historical_candidates.merge(
    comparison[
        ["Date", "Symbol", "Adjustment_Ratio"]
    ],
    on=["Date", "Symbol"],
    how="left"
)

print(
    "EXTREME EVENTS WITHOUT EXACT REGISTERED EVENT:",
    len(historical_candidates)
)

print("\nEVENTS BEFORE 2011:")

historical_pre2011 = historical_candidates[
    historical_candidates["Date"] < "2011-01-01"
].sort_values(
    "Daily_Return",
    key=lambda x: x.abs(),
    ascending=False
)

display(
    historical_pre2011[
        [
            "Date",
            "Symbol",
            "Previous_Close",
            "Open",
            "Close",
            "Daily_Return",
            "Trading_Gap_Days",
            "Adjustment_Ratio"
        ]
    ].head(40)
)


# ========================= CELL 62 =========================
# TASK 1 — COMPLETE EXTREME EVENT CLASSIFICATION

import pandas as pd
from pathlib import Path

processed_dir = Path.cwd().parent / "data" / "processed"

# Load existing records
event_review = pd.read_csv(
    processed_dir / "event_review.csv"
)

corporate_events = pd.read_csv(
    processed_dir / "corporate_action_events.csv"
)

event_review["Date"] = pd.to_datetime(event_review["Date"])
corporate_events["Date"] = pd.to_datetime(corporate_events["Date"])

# Prepare the extreme event dataset
events = extreme_audit.copy()
events["Date"] = pd.to_datetime(events["Date"])

# Merge existing event-review records
review_columns = [
    "Date",
    "Symbol",
    "Possible_Adjustment_Class",
    "Verification_Status",
    "Review_Notes"
]

events = events.merge(
    event_review[review_columns],
    on=["Date", "Symbol"],
    how="left"
)

# Merge registered corporate actions
events = events.merge(
    corporate_events[
        ["Date", "Symbol", "Factor", "Action", "Verification"]
    ].rename(
        columns={
            "Factor": "Registered_Factor",
            "Action": "Registered_Action",
            "Verification": "Corporate_Verification"
        }
    ),
    on=["Date", "Symbol"],
    how="left"
)

# Classify the event based on available evidence
events["Review_Category"] = "No existing review record"

events.loc[
    events["Verification_Status"].notna(),
    "Review_Category"
] = "Existing event review"

events.loc[
    events["Registered_Factor"].notna(),
    "Review_Category"
] = "Exact registered corporate action"

# Identify extended history gaps
events.loc[
    events["Trading_Gap_Days"] > 5,
    "Review_Category"
] = "Extended history gap"

print("TOTAL EVENTS:", len(events))

print("\nCLASSIFICATION SUMMARY:")
display(
    events["Review_Category"]
    .value_counts()
    .to_frame("Count")
)

print("\nVERIFICATION SUMMARY:")
display(
    events["Verification_Status"]
    .fillna("No review record")
    .value_counts()
    .to_frame("Count")
)

print("\nTOP 40 EVENTS FOR REVIEW:")
display(
    events[
        [
            "Date",
            "Symbol",
            "Daily_Return",
            "Trading_Gap_Days",
            "Review_Category",
            "Possible_Adjustment_Class",
            "Verification_Status",
            "Registered_Factor",
            "Registered_Action"
        ]
    ].sort_values(
        "Daily_Return",
        key=lambda x: x.abs(),
        ascending=False
    ).head(40)
)


# ========================= CELL 63 =========================
# TASK 2 — FIX AND DISPLAY UNREVIEWED EVENTS

unreviewed_events = unreviewed_events.drop(
    columns=["Adjustment_Ratio"],
    errors="ignore"
)

unreviewed_events = unreviewed_events.merge(
    comparison[
        ["Date", "Symbol", "Adjustment_Ratio"]
    ],
    on=["Date", "Symbol"],
    how="left",
    validate="one_to_one"
)

print("UNREVIEWED EVENTS:", len(unreviewed_events))

print("\nMOST EXTREME UNREVIEWED EVENTS:")

display(
    unreviewed_events.sort_values(
        "Absolute_Return",
        ascending=False
    )[
        [
            "Date",
            "Symbol",
            "Previous_Close",
            "Open",
            "High",
            "Low",
            "Close",
            "Daily_Return",
            "Adjustment_Ratio",
            "Trading_Gap_Days"
        ]
    ].head(30)
)


# ========================= CELL 64 =========================
# TASK 3 — PRICE CONTINUITY AND RETURN VALIDATION

continuity = analysis_df.copy()

continuity["Previous_Close"] = (
    continuity.groupby("Symbol")["Close"].shift(1)
)

continuity["Calculated_Return"] = (
    continuity["Close"] / continuity["Previous_Close"] - 1
)

continuity["Source_PrevClose_Return"] = (
    continuity["Close"] / continuity["Prev Close"] - 1
)

continuity["PrevClose_Difference_Pct"] = (
    continuity["Prev Close"] / continuity["Previous_Close"] - 1
)

continuity["OHLC_Range_Check"] = (
    (continuity["Low"] <= continuity["High"])
    & (continuity["Open"] >= continuity["Low"])
    & (continuity["Open"] <= continuity["High"])
    & (continuity["Close"] >= continuity["Low"])
    & (continuity["Close"] <= continuity["High"])
)

# Inspect the 30 largest unreviewed events
event_check = unreviewed_events[
    ["Date", "Symbol", "Daily_Return"]
].merge(
    continuity[
        [
            "Date",
            "Symbol",
            "Previous_Close",
            "Prev Close",
            "Calculated_Return",
            "Source_PrevClose_Return",
            "PrevClose_Difference_Pct",
            "OHLC_Range_Check"
        ]
    ],
    on=["Date", "Symbol"],
    how="left",
    validate="one_to_one"
)

display(
    event_check.sort_values(
        "Daily_Return",
        key=lambda x: x.abs(),
        ascending=False
    ).head(30).round(5)
)

print("\nVALIDATION SUMMARY")

print(
    "Calculated return matches existing Daily_Return:",
    np.allclose(
        event_check["Calculated_Return"],
        event_check["Daily_Return"],
        equal_nan=True
    )
)

print(
    "Events with OHLC inconsistency:",
    (~event_check["OHLC_Range_Check"]).sum()
)

print(
    "Events with Prev Close difference above 1%:",
    (event_check["PrevClose_Difference_Pct"].abs() > 0.01).sum()
)


# ========================= CELL 65 =========================

# TASK 4 — AUDIT TRADING-DATE GAPS

gap_audit = analysis_df[
    ["Date", "Symbol"]
].copy()

gap_audit["Previous_Date"] = (
    gap_audit.groupby("Symbol")["Date"].shift(1)
)

gap_audit["Calendar_Gap_Days"] = (
    gap_audit["Date"] - gap_audit["Previous_Date"]
).dt.days

gap_audit["Daily_Return"] = analysis_df["Daily_Return"]

print("CALENDAR GAP DISTRIBUTION")

display(
    gap_audit["Calendar_Gap_Days"]
    .value_counts()
    .sort_index()
    .head(20)
    .to_frame("Observation_Count")
)

print("\nLARGEST GAPS")

display(
    gap_audit.sort_values(
        "Calendar_Gap_Days",
        ascending=False
    ).head(30)
)

print("\nGAPS ABOVE 5 CALENDAR DAYS")

large_gaps = gap_audit[
    gap_audit["Calendar_Gap_Days"] > 5
].copy()

print("Total gaps above 5 days:", len(large_gaps))

display(
    large_gaps[
        [
            "Symbol",
            "Previous_Date",
            "Date",
            "Calendar_Gap_Days",
            "Daily_Return"
        ]
    ].head(40)
)



# ========================= CELL 66 =========================

# TASK 5 — DISTINGUISH MARKET CLOSURES FROM MISSING STOCK RECORDS

market_dates = pd.DatetimeIndex(
    analysis_df["Date"].drop_duplicates().sort_values()
)

gap_audit["Market_Sessions_Elapsed"] = [
    (
        market_dates.searchsorted(current, side="right")
        - market_dates.searchsorted(previous, side="right")
        + 1
    )
    if pd.notna(previous) else np.nan
    for previous, current in zip(
        gap_audit["Previous_Date"],
        gap_audit["Date"]
    )
]

# One means the stock's next record is on the next available
# market date in the dataset.
gap_audit["Missed_Market_Sessions"] = (
    gap_audit["Market_Sessions_Elapsed"] - 1
)

gap_audit["Gap_Classification"] = np.select(
    [
        gap_audit["Market_Sessions_Elapsed"].isna(),
        gap_audit["Missed_Market_Sessions"] == 0,
        gap_audit["Missed_Market_Sessions"] > 0
    ],
    [
        "First observation",
        "No market session missed",
        "Stock records missing on market dates"
    ],
    default="Needs review"
)

print("GAP CLASSIFICATION SUMMARY")

display(
    gap_audit["Gap_Classification"]
    .value_counts()
    .to_frame("Count")
)

print("\nGAPS WHERE MARKET SESSIONS WERE MISSED")

missed_sessions = gap_audit[
    gap_audit["Missed_Market_Sessions"] > 0
].copy()

display(
    missed_sessions.sort_values(
        "Missed_Market_Sessions",
        ascending=False
    )[
        [
            "Symbol",
            "Previous_Date",
            "Date",
            "Calendar_Gap_Days",
            "Market_Sessions_Elapsed",
            "Missed_Market_Sessions",
            "Daily_Return"
        ]
    ].head(40)
)

print("\nTOTAL RECORDS SPANNING MISSED MARKET SESSIONS:",
      len(missed_sessions))



# ========================= CELL 67 =========================

# TASK 5B — CORRECT MARKET SESSION GAP AUDIT

market_dates = pd.DatetimeIndex(
    analysis_df["Date"].drop_duplicates().sort_values()
)

gap_audit["Market_Sessions_Elapsed"] = [
    (
        market_dates.searchsorted(current, side="left")
        - market_dates.searchsorted(previous, side="left")
    )
    if pd.notna(previous) else np.nan
    for previous, current in zip(
        gap_audit["Previous_Date"],
        gap_audit["Date"]
    )
]

gap_audit["Missed_Market_Sessions"] = (
    gap_audit["Market_Sessions_Elapsed"] - 1
)

gap_audit["Gap_Classification"] = np.select(
    [
        gap_audit["Previous_Date"].isna(),
        gap_audit["Missed_Market_Sessions"] == 0,
        gap_audit["Missed_Market_Sessions"] > 0
    ],
    [
        "First observation",
        "No market session missed",
        "Stock records missing on market dates"
    ],
    default="Needs review"
)

print("CORRECTED GAP CLASSIFICATION")

display(
    gap_audit["Gap_Classification"]
    .value_counts()
    .to_frame("Count")
)

print("\nGAPS WITH ACTUAL MISSING MARKET SESSIONS")

missed_sessions = gap_audit[
    gap_audit["Missed_Market_Sessions"] > 0
].copy()

display(
    missed_sessions.sort_values(
        "Missed_Market_Sessions",
        ascending=False
    )[
        [
            "Symbol",
            "Previous_Date",
            "Date",
            "Calendar_Gap_Days",
            "Market_Sessions_Elapsed",
            "Missed_Market_Sessions",
            "Daily_Return"
        ]
    ].head(30)
)

print("\nTOTAL MISSED-SESSION RECORDS:", len(missed_sessions))



# ========================= CELL 68 =========================

# TASK 6 — CREATE RETURN QUALITY FLAGS

return_quality = analysis_df[
    ["Date", "Symbol", "Close", "Daily_Return", "Log_Return"]
].copy()

return_quality["Previous_Date"] = (
    gap_audit["Previous_Date"].values
)

return_quality["Missed_Market_Sessions"] = (
    gap_audit["Missed_Market_Sessions"].values
)

return_quality["Calendar_Gap_Days"] = (
    gap_audit["Calendar_Gap_Days"].values
)

# Flag unusually long intervals between records
return_quality["Gap_Flag"] = (
    return_quality["Missed_Market_Sessions"] > 0
)

# Separate severe historical breaks from smaller gaps
return_quality["Return_Quality"] = np.select(
    [
        return_quality["Previous_Date"].isna(),
        return_quality["Calendar_Gap_Days"] > 30,
        return_quality["Missed_Market_Sessions"] > 0
    ],
    [
        "First observation",
        "Major historical gap",
        "Potential missing market sessions"
    ],
    default="Normal interval"
)

print("RETURN QUALITY SUMMARY")

display(
    return_quality["Return_Quality"]
    .value_counts()
    .to_frame("Count")
)

print("\nMAJOR HISTORICAL GAPS")

display(
    return_quality[
        return_quality["Return_Quality"] == "Major historical gap"
    ][
        [
            "Date",
            "Symbol",
            "Previous_Date",
            "Calendar_Gap_Days",
            "Daily_Return",
            "Return_Quality"
        ]
    ]
)

print("\nPOTENTIAL MISSING MARKET SESSIONS:",
      (return_quality["Return_Quality"] ==
       "Potential missing market sessions").sum())



# ========================= CELL 69 =========================

# TASK 7 — BUILD RESEARCH RETURN DATASET

research_returns = return_quality.copy()

# Exclude only major historical gaps from one-session return analysis
research_returns["Eligible_For_Daily_Volatility"] = (
    research_returns["Return_Quality"] != "Major historical gap"
)

# Keep flagged observations visible
research_returns["Research_Return"] = (
    research_returns["Daily_Return"].where(
        research_returns["Eligible_For_Daily_Volatility"]
    )
)

research_returns["Research_Log_Return"] = (
    research_returns["Log_Return"].where(
        research_returns["Eligible_For_Daily_Volatility"]
    )
)

print("RESEARCH DATASET SUMMARY")

print("Total observations:", len(research_returns))

print(
    "Eligible observations:",
    research_returns["Eligible_For_Daily_Volatility"].sum()
)

print(
    "Excluded major historical gaps:",
    (~research_returns["Eligible_For_Daily_Volatility"]).sum()
)

print(
    "Smaller-gap observations retained:",
    (
        research_returns["Return_Quality"]
        == "Potential missing market sessions"
    ).sum()
)

print("\nRETURN STATISTICS — ORIGINAL")

display(
    research_returns["Daily_Return"].describe()
)

print("\nRETURN STATISTICS — RESEARCH")

display(
    research_returns["Research_Return"].describe()
)



# ========================= CELL 70 =========================

# TASK 8 — FINAL EXTREME-RETURN RISK AUDIT

extreme_threshold = 0.15

extreme_research = research_returns[
    research_returns["Research_Return"].abs() > extreme_threshold
].copy()

# Attach event-review classifications
review_lookup = event_review[
    [
        "Date",
        "Symbol",
        "Possible_Adjustment_Class",
        "Verification_Status"
    ]
].drop_duplicates(["Date", "Symbol"])

extreme_research = extreme_research.merge(
    review_lookup,
    on=["Date", "Symbol"],
    how="left",
    validate="one_to_one"
)

print("EXTREME RETURNS IN RESEARCH DATASET:",
      len(extreme_research))

print("\nVERIFICATION STATUS")

display(
    extreme_research["Verification_Status"]
    .fillna("No review record")
    .value_counts()
    .to_frame("Count")
)

print("\nEXTREME RETURNS BY YEAR")

extreme_research["Year"] = (
    pd.to_datetime(extreme_research["Date"]).dt.year
)

display(
    extreme_research.groupby("Year").size()
    .to_frame("Extreme_Event_Count")
)

print("\nTOP 20 EXTREME RETURNS")

display(
    extreme_research.assign(
        Absolute_Return=lambda x: x["Research_Return"].abs()
    ).sort_values(
        "Absolute_Return",
        ascending=False
    )[
        [
            "Date",
            "Symbol",
            "Research_Return",
            "Return_Quality",
            "Possible_Adjustment_Class",
            "Verification_Status"
        ]
    ].head(20)
)



# ========================= CELL 71 =========================

# TASK 9 — ORIGINAL VS ADJUSTED EXTREME EVENT COMPARISON

# Select the 20 largest absolute returns
top_extreme_keys = (
    extreme_research.assign(
        Absolute_Return=lambda x: x["Research_Return"].abs()
    )
    .nlargest(20, "Absolute_Return")[
        ["Date", "Symbol"]
    ]
)

# Original cleaned prices
original_prices = pd.read_csv(
    processed_dir / "nifty50_cleaned.csv"
)

original_prices["Date"] = pd.to_datetime(
    original_prices["Date"]
)

# Adjusted prices
adjusted_prices = pd.read_csv(
    processed_dir / "nifty50_adjusted_prices.csv"
)

adjusted_prices["Date"] = pd.to_datetime(
    adjusted_prices["Date"]
)

# Match the same dates and stocks
original_selected = top_extreme_keys.merge(
    original_prices[
        ["Date", "Symbol", "Prev Close", "Close"]
    ],
    on=["Date", "Symbol"],
    how="left"
).rename(
    columns={
        "Prev Close": "Original_Prev_Close",
        "Close": "Original_Close"
    }
)

adjusted_selected = top_extreme_keys.merge(
    adjusted_prices[
        ["Date", "Symbol", "Prev Close", "Close"]
    ],
    on=["Date", "Symbol"],
    how="left"
).rename(
    columns={
        "Prev Close": "Adjusted_Prev_Close",
        "Close": "Adjusted_Close"
    }
)

comparison_extremes = original_selected.merge(
    adjusted_selected,
    on=["Date", "Symbol"],
    validate="one_to_one"
)

comparison_extremes["Original_Return"] = (
    comparison_extremes["Original_Close"]
    / comparison_extremes["Original_Prev_Close"] - 1
)

comparison_extremes["Adjusted_Return"] = (
    comparison_extremes["Adjusted_Close"]
    / comparison_extremes["Adjusted_Prev_Close"] - 1
)

comparison_extremes["Adjustment_Ratio"] = (
    comparison_extremes["Original_Close"]
    / comparison_extremes["Adjusted_Close"]
)

display(
    comparison_extremes[
        [
            "Date",
            "Symbol",
            "Original_Prev_Close",
            "Original_Close",
            "Original_Return",
            "Adjusted_Prev_Close",
            "Adjusted_Close",
            "Adjusted_Return",
            "Adjustment_Ratio"
        ]
    ].round(5)
)



# ========================= CELL 72 =========================

# TASK 10 — INVESTIGATE PRICE HISTORY AROUND EXTREME EVENTS

event_keys = top_extreme_keys.copy()

history = analysis_df.sort_values(
    ["Symbol", "Date"]
).copy()

history["Previous_Close"] = (
    history.groupby("Symbol")["Close"].shift(1)
)

history["Daily_Return"] = (
    history.groupby("Symbol")["Close"].pct_change()
)

# Collect 5 observations before and after each event
history_windows = []

for _, event in event_keys.iterrows():

    symbol = event["Symbol"]
    event_date = event["Date"]

    stock_history = history[
        history["Symbol"] == symbol
    ].reset_index(drop=True)

    event_positions = stock_history.index[
        stock_history["Date"] == event_date
    ].tolist()

    if not event_positions:
        continue

    position = event_positions[0]

    start = max(0, position - 5)
    end = min(len(stock_history), position + 6)

    window = stock_history.iloc[start:end].copy()

    window["Event_Date"] = event_date
    window["Days_From_Event"] = range(
        start - position,
        end - position
    )

    history_windows.append(window)

history_windows_df = pd.concat(
    history_windows,
    ignore_index=True
)

display(
    history_windows_df[
        [
            "Event_Date",
            "Symbol",
            "Date",
            "Days_From_Event",
            "Previous_Close",
            "Open",
            "High",
            "Low",
            "Close",
            "Daily_Return"
        ]
    ].round(4)
)



# ========================= CELL 73 =========================

# TASK 11 — SUMMARISE PRICE DISCONTINUITIES

event_summary = []

for _, event in top_extreme_keys.iterrows():

    symbol = event["Symbol"]
    event_date = event["Date"]

    stock = history[
        history["Symbol"] == symbol
    ].reset_index(drop=True)

    positions = stock.index[
        stock["Date"] == event_date
    ].tolist()

    if not positions:
        continue

    pos = positions[0]

    before = stock.iloc[max(0, pos - 5):pos]
    event_row = stock.iloc[pos]
    after = stock.iloc[pos + 1:min(len(stock), pos + 6)]

    previous_close = (
        before.iloc[-1]["Close"] if len(before) else np.nan
    )

    close_after_5 = (
        after.iloc[-1]["Close"] if len(after) == 5 else np.nan
    )

    event_summary.append({
        "Date": event_date,
        "Symbol": symbol,
        "Previous_Close": previous_close,
        "Event_Close": event_row["Close"],
        "Event_Return": event_row["Daily_Return"],
        "Close_After_5_Records": close_after_5,
        "Post_Event_Change": (
            close_after_5 / event_row["Close"] - 1
            if pd.notna(close_after_5) else np.nan
        ),
        "Pre_Event_Average": (
            before["Close"].mean() if len(before) else np.nan
        ),
        "Post_Event_Average": (
            after["Close"].mean() if len(after) else np.nan
        )
    })

event_summary_df = pd.DataFrame(event_summary)

display(
    event_summary_df.sort_values(
        "Event_Return"
    ).round(4)
)



# ========================= CELL 74 =========================

# TASK 12 — HISTORICAL CORPORATE ACTION REGISTER AUDIT

corporate_register = pd.read_csv(
    processed_dir / "corporate_action_events.csv"
)

corporate_register["Date"] = pd.to_datetime(
    corporate_register["Date"]
)

print("TOTAL REGISTERED CORPORATE ACTIONS:",
      len(corporate_register))

print("\nEVENTS BEFORE 2011:")

display(
    corporate_register[
        corporate_register["Date"] < "2011-01-01"
    ].sort_values(
        ["Symbol", "Date"]
    )
)

print("\nEVENTS FROM 2011 ONWARDS:")

display(
    corporate_register[
        corporate_register["Date"] >= "2011-01-01"
    ].sort_values(
        ["Symbol", "Date"]
    )
)

print("\nVERIFICATION STATUS:")

display(
    corporate_register["Verification"]
    .value_counts()
    .to_frame("Count")
)



# ========================= CELL 75 =========================
# TASK 13 — IDENTIFY HISTORICAL CORPORATE ACTION COVERAGE GAPS

historical_extremes = extreme_research.copy()

historical_extremes["Date"] = pd.to_datetime(
    historical_extremes["Date"]
)

historical_extremes = historical_extremes[
    (historical_extremes["Date"] < "2011-01-01")
].copy()

historical_extremes = historical_extremes.sort_values(
    "Research_Return"
)

historical_extremes["Return_Percent"] = (
    historical_extremes["Research_Return"] * 100
).round(2)

historical_extremes["Existing_Review"] = (
    historical_extremes["Verification_Status"]
    .fillna("No review record")
)

print("HISTORICAL EXTREME EVENTS (2000–2010)")
print("Total events:", len(historical_extremes))

display(
    historical_extremes[
        [
            "Date",
            "Symbol",
            "Research_Return",
            "Return_Percent",
            "Existing_Review"
        ]
    ].head(40)
)

print("\nEVENTS BY YEAR")

display(
    historical_extremes
    .groupby(historical_extremes["Date"].dt.year)
    .size()
    .rename("Extreme_Event_Count")
    .to_frame()
)

print("\nREVIEW STATUS")

display(
    historical_extremes["Existing_Review"]
    .value_counts()
    .to_frame("Count")
)


# ========================= CELL 76 =========================
# TASK 14 — TOP 40 HISTORICAL EXTREME-EVENT FORENSIC AUDIT

# Select the 40 largest absolute returns
top_40 = (
    historical_extremes
    .assign(
        Absolute_Return=lambda x: x["Research_Return"].abs()
    )
    .nlargest(40, "Absolute_Return")
    [["Date", "Symbol", "Research_Return", "Existing_Review"]]
    .copy()
)

# Prepare source OHLC data and previous-record information
price_audit = (
    analysis_df
    .sort_values(["Symbol", "Date"])
    .copy()
)

price_audit["Previous_Date"] = (
    price_audit.groupby("Symbol")["Date"].shift(1)
)

price_audit["Previous_Record_Close"] = (
    price_audit.groupby("Symbol")["Close"].shift(1)
)

price_columns = [
    "Date", "Symbol", "Previous_Date",
    "Previous_Record_Close", "Prev Close",
    "Open", "High", "Low", "Close"
]

top_40_audit = top_40.merge(
    price_audit[price_columns],
    on=["Date", "Symbol"],
    how="left",
    validate="one_to_one"
)

# Add adjustment ratio
top_40_audit = top_40_audit.merge(
    comparison[
        ["Date", "Symbol", "Adjustment_Ratio"]
    ],
    on=["Date", "Symbol"],
    how="left",
    validate="one_to_one"
)

# Add market-session gap information
top_40_audit = top_40_audit.merge(
    return_quality[
        ["Date", "Symbol", "Missed_Market_Sessions", "Return_Quality"]
    ],
    on=["Date", "Symbol"],
    how="left",
    validate="one_to_one"
)

top_40_audit["Calendar_Gap_Days"] = (
    top_40_audit["Date"] - top_40_audit["Previous_Date"]
).dt.days

top_40_audit["Close_to_Previous_Close_Ratio"] = (
    top_40_audit["Close"]
    / top_40_audit["Previous_Record_Close"]
)

top_40_audit["Close_to_Source_PrevClose_Ratio"] = (
    top_40_audit["Close"]
    / top_40_audit["Prev Close"]
)

top_40_audit["Return_Percent"] = (
    top_40_audit["Research_Return"] * 100
).round(2)

display(
    top_40_audit[
        [
            "Date", "Symbol", "Return_Percent",
            "Previous_Date", "Calendar_Gap_Days",
            "Missed_Market_Sessions", "Return_Quality",
            "Previous_Record_Close", "Prev Close",
            "Open", "High", "Low", "Close",
            "Close_to_Previous_Close_Ratio",
            "Close_to_Source_PrevClose_Ratio",
            "Adjustment_Ratio", "Existing_Review"
        ]
    ].round(4)
)


# ========================= CELL 77 =========================
# TASK 15 — CORPORATE ACTION ADJUSTMENT GAP AUDIT

candidate_events = pd.DataFrame([
    {
        "Symbol": "ITC",
        "Event_Date": "2005-09-21",
        "Expected_Factor": 15.0,
        "Action": "1:2 bonus + 10:1 split",
        "Evidence": "Secondary source"
    },
    {
        "Symbol": "HINDLEVER",
        "Event_Date": "2000-07-05",
        "Expected_Factor": 10.0,
        "Action": "Face value split 10 to 1",
        "Evidence": "Delhi Stock Exchange circular; ex-date 2000-07-03"
    },
    {
        "Symbol": "CIPLA",
        "Event_Date": "2004-05-12",
        "Expected_Factor": 5.0,
        "Action": "Face value split 10 to 2",
        "Evidence": "Secondary source; ex-date 2004-05-11"
    },
    {
        "Symbol": "SUNPHARMA",
        "Event_Date": "2010-11-25",
        "Expected_Factor": 5.0,
        "Action": "Face value split 5 to 1",
        "Evidence": "Secondary source"
    },
    {
        "Symbol": "CIPLA",
        "Event_Date": "2006-04-24",
        "Expected_Factor": 2.5,
        "Action": "Bonus issue 3:2",
        "Evidence": "Secondary source"
    },
    {
        "Symbol": "SUNPHARMA",
        "Event_Date": "2000-03-08",
        "Expected_Factor": 3.0,
        "Action": "Bonus issue 2:1",
        "Evidence": "Secondary source; ex-date 2000-03-06"
    }
])

candidate_events["Event_Date"] = pd.to_datetime(
    candidate_events["Event_Date"]
)

candidate_audit = candidate_events.merge(
    top_40_audit[
        [
            "Symbol",
            "Date",
            "Return_Percent",
            "Adjustment_Ratio",
            "Previous_Record_Close",
            "Close"
        ]
    ],
    left_on=["Symbol", "Event_Date"],
    right_on=["Symbol", "Date"],
    how="left"
)

candidate_audit["Adjustment_Ratio"] = (
    candidate_audit["Adjustment_Ratio"].fillna(1.0)
)

candidate_audit["Factor_Gap"] = (
    candidate_audit["Expected_Factor"]
    / candidate_audit["Adjustment_Ratio"]
)

display(
    candidate_audit[
        [
            "Symbol",
            "Event_Date",
            "Action",
            "Expected_Factor",
            "Adjustment_Ratio",
            "Factor_Gap",
            "Return_Percent",
            "Evidence"
        ]
    ].round(4)
)


# ========================= CELL 78 =========================
# TASK 16 — SIX-EVENT PRICE-WINDOW RECONCILIATION

event_windows = []

for _, event in candidate_events.iterrows():

    symbol = event["Symbol"]
    event_date = event["Event_Date"]

    original_window = original_df[
        original_df["Symbol"] == symbol
    ].copy()

    original_window["Date"] = pd.to_datetime(
        original_window["Date"]
    )

    original_window = original_window.sort_values("Date")

    # Locate the event date in the available trading records
    event_position = original_window[
        original_window["Date"] == event_date
    ].index

    if len(event_position) == 0:
        print(f"Event date not found: {symbol} {event_date.date()}")
        continue

    position = original_window.index.get_loc(event_position[0])

    start = max(0, position - 4)
    end = min(len(original_window), position + 5)

    window = original_window.iloc[start:end].copy()

    adjusted_window = adjusted_df[
        adjusted_df["Symbol"] == symbol
    ][["Date", "Close"]].copy()

    adjusted_window["Date"] = pd.to_datetime(
        adjusted_window["Date"]
    )

    window = window.merge(
        adjusted_window,
        on="Date",
        how="left",
        suffixes=("_Original", "_Adjusted"),
        validate="one_to_one"
    )

    window["Adjustment_Ratio"] = (
        window["Close_Original"] / window["Close_Adjusted"]
    )

    window["Event_Date"] = event_date
    window["Expected_Factor"] = event["Expected_Factor"]
    window["Action"] = event["Action"]

    event_windows.append(window)

event_window_df = pd.concat(
    event_windows,
    ignore_index=True
)

display(
    event_window_df[
        [
            "Symbol",
            "Date",
            "Event_Date",
            "Action",
            "Expected_Factor",
            "Prev Close",
            "Close_Original",
            "Close_Adjusted",
            "Adjustment_Ratio"
        ]
    ].round(4)
)


# ========================= CELL 79 =========================
print("Current notebook variables:")
print(sorted([
    name for name in globals()
    if not name.startswith("_")
    and not callable(globals()[name])
])[-100:])


# ========================= CELL 80 =========================
from pathlib import Path
import pandas as pd
import numpy as np

PROJECT_ROOT = Path.cwd().parent

print("Current directory:", Path.cwd())
print("Project root:", PROJECT_ROOT)
print("Project root exists:", PROJECT_ROOT.exists())
print("Adjusted data exists:", (
    PROJECT_ROOT / "data" / "processed" /
    "nifty50_adjusted_prices.csv"
).exists())


# ========================= CELL 81 =========================
# TASK 2 — PORTFOLIO SELECTION PREPARATION

adjusted_path = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "nifty50_adjusted_prices.csv"
)

prices = pd.read_csv(adjusted_path)

prices["Date"] = pd.to_datetime(prices["Date"])

print("Adjusted price data shape:", prices.shape)
print("\nColumns:")
print(prices.columns.tolist())

print("\nDate range:")
print(prices["Date"].min(), "to", prices["Date"].max())

print("\nUnique stocks:", prices["Symbol"].nunique())

display(prices.head())


# ========================= CELL 82 =========================
# TASK 2 — STOCK HISTORY COVERAGE AUDIT

stock_coverage = (
    prices.groupby("Symbol")
    .agg(
        First_Date=("Date", "min"),
        Last_Date=("Date", "max"),
        Trading_Records=("Date", "count"),
        Unique_Dates=("Date", "nunique")
    )
    .reset_index()
)

stock_coverage["History_Years"] = (
    (stock_coverage["Last_Date"] - stock_coverage["First_Date"])
    .dt.days / 365.25
).round(2)

stock_coverage = stock_coverage.sort_values(
    "First_Date"
).reset_index(drop=True)

print("Total stocks:", len(stock_coverage))
print("\nHistorical coverage summary:")

display(
    stock_coverage[
        ["First_Date", "Last_Date", "Trading_Records"]
    ].describe()
)

print("\nStocks with shortest historical coverage:")

display(
    stock_coverage.sort_values(
        "Trading_Records"
    ).head(15)
)

print("\nStocks with longest historical coverage:")

display(
    stock_coverage.sort_values(
        "Trading_Records",
        ascending=False
    ).head(15)
)


# ========================= CELL 83 =========================
# TASK 2 — PORTFOLIO ELIGIBILITY ANALYSIS

coverage_eligibility = stock_coverage.copy()

requirements = [3, 5, 7, 10, 15, 20]

eligibility_results = []

for years in requirements:

    eligible = coverage_eligibility[
        coverage_eligibility["History_Years"] >= years
    ]

    eligibility_results.append({
        "Minimum_History_Years": years,
        "Eligible_Stocks": len(eligible),
        "Excluded_Stocks": len(coverage_eligibility) - len(eligible),
        "Eligible_Stock_List": ", ".join(
            eligible["Symbol"].tolist()
        )
    })

eligibility_df = pd.DataFrame(eligibility_results)

display(eligibility_df)


# ========================= CELL 84 =========================
# TASK 2 — DEFINE INITIAL PORTFOLIO SCREENING UNIVERSE

MIN_HISTORY_YEARS = 5

eligible_symbols = (
    stock_coverage.loc[
        stock_coverage["History_Years"] >= MIN_HISTORY_YEARS,
        "Symbol"
    ]
    .sort_values()
    .tolist()
)

screening_prices = prices[
    prices["Symbol"].isin(eligible_symbols)
].copy()

print("Minimum history:", MIN_HISTORY_YEARS, "years")
print("Eligible stocks:", len(eligible_symbols))
print("Screening dataset shape:", screening_prices.shape)

print("\nEligible stocks:")
print(eligible_symbols)

display(
    screening_prices.groupby("Symbol")
    .agg(
        First_Date=("Date", "min"),
        Last_Date=("Date", "max"),
        Trading_Records=("Date", "count")
    )
    .sort_values("Trading_Records", ascending=False)
)


# ========================= CELL 85 =========================
# TASK 2 — HISTORICAL TICKER IDENTITY AUDIT

ticker_groups = {
    "Hindustan Unilever": ["HINDLEVER", "HINDUNILVR"],
    "Hero MotoCorp": ["HEROHONDA", "HEROMOTOCO"],
    "Hindalco": ["HINDALC0", "HINDALCO"],
    "Infosys": ["INFOSYSTCH", "INFY"],
    "Axis Bank": ["UTIBANK", "AXISBANK"],
    "Tata Steel": ["TISCO", "TATASTEEL"],
    "Bajaj Finance": ["BAJAUTOFIN", "BAJFINANCE"]
}

for company, symbols in ticker_groups.items():

    print(f"\n{company}")

    display(
        stock_coverage[
            stock_coverage["Symbol"].isin(symbols)
        ][
            [
                "Symbol",
                "First_Date",
                "Last_Date",
                "Trading_Records"
            ]
        ].sort_values("First_Date")
    )


# ========================= CELL 86 =========================
# TASK 2 — HISTORICAL TICKER NORMALIZATION

ticker_mapping = {
    "HINDLEVER": "HINDUNILVR",
    "HEROHONDA": "HEROMOTOCO",
    "HINDALC0": "HINDALCO",
    "INFOSYSTCH": "INFY",
    "UTIBANK": "AXISBANK",
    "TISCO": "TATASTEEL",
    "BAJAUTOFIN": "BAJFINANCE"
}

normalized_prices = prices.copy()

normalized_prices["Original_Symbol"] = (
    normalized_prices["Symbol"]
)

normalized_prices["Symbol"] = (
    normalized_prices["Symbol"]
    .replace(ticker_mapping)
)

print("Original unique symbols:", prices["Symbol"].nunique())
print("Normalized unique symbols:", normalized_prices["Symbol"].nunique())

print("\nTicker mapping:")
display(
    pd.DataFrame(
        list(ticker_mapping.items()),
        columns=["Old_Symbol", "Normalized_Symbol"]
    )
)

print("\nNormalized company coverage:")

normalized_coverage = (
    normalized_prices.groupby("Symbol")
    .agg(
        First_Date=("Date", "min"),
        Last_Date=("Date", "max"),
        Trading_Records=("Date", "count"),
        Unique_Dates=("Date", "nunique")
    )
    .reset_index()
)

display(
    normalized_coverage[
        normalized_coverage["Symbol"].isin(
            ticker_mapping.values()
        )
    ].sort_values("Symbol")
)


# ========================= CELL 87 =========================
# TASK 2 — HISTORICAL TICKER TRANSITION AUDIT

transition_audit = []

for old_symbol, new_symbol in ticker_mapping.items():

    old_data = normalized_prices[
        normalized_prices["Original_Symbol"] == old_symbol
    ].sort_values("Date")

    new_data = normalized_prices[
        normalized_prices["Original_Symbol"] == new_symbol
    ].sort_values("Date")

    if old_data.empty or new_data.empty:
        continue

    old_last = old_data.iloc[-1]
    new_first = new_data.iloc[0]

    transition_audit.append({
        "Old_Symbol": old_symbol,
        "New_Symbol": new_symbol,
        "Old_Last_Date": old_last["Date"],
        "New_First_Date": new_first["Date"],
        "Calendar_Gap_Days": (
            new_first["Date"] - old_last["Date"]
        ).days,
        "Old_Last_Close": old_last["Close"],
        "New_First_Close": new_first["Close"],
        "New_First_Prev_Close": new_first["Prev Close"],
        "Close_Transition_Ratio": (
            new_first["Close"] / old_last["Close"]
        ),
        "PrevClose_Transition_Ratio": (
            new_first["Prev Close"] / old_last["Close"]
        )
    })

transition_audit_df = pd.DataFrame(transition_audit)

display(transition_audit_df.round(4))


# ========================= CELL 88 =========================
# RESTORE — ORIGINAL VS ADJUSTED PRICE COMPARISON

original_path = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "nifty50_cleaned.csv"
)

adjusted_path = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "nifty50_adjusted_prices.csv"
)

original_df = pd.read_csv(original_path)
adjusted_df = pd.read_csv(adjusted_path)

original_df["Date"] = pd.to_datetime(original_df["Date"])
adjusted_df["Date"] = pd.to_datetime(adjusted_df["Date"])

comparison = original_df[
    ["Date", "Symbol", "Close"]
].merge(
    adjusted_df[["Date", "Symbol", "Close"]],
    on=["Date", "Symbol"],
    how="inner",
    suffixes=("_Original", "_Adjusted"),
    validate="one_to_one"
)

comparison["Adjustment_Ratio"] = (
    comparison["Close_Original"]
    / comparison["Close_Adjusted"]
)

print("Comparison shape:", comparison.shape)
print(
    "Unique original symbols:",
    comparison["Symbol"].nunique()
)
print(
    "Adjustment ratio range:",
    comparison["Adjustment_Ratio"].min(),
    "to",
    comparison["Adjustment_Ratio"].max()
)

display(comparison.head())


# ========================= CELL 89 =========================
transition_ratio_audit = []

for old_symbol, new_symbol in ticker_mapping.items():

    old_data = (
        comparison[comparison["Symbol"] == old_symbol]
        .sort_values("Date")
    )

    new_data = (
        comparison[comparison["Symbol"] == new_symbol]
        .sort_values("Date")
    )

    old_transition = transition_audit_df[
        transition_audit_df["Old_Symbol"] == old_symbol
    ].iloc[0]

    transition_date = pd.Timestamp(old_transition["New_First_Date"])

    old_ratio = old_data.iloc[-1]["Adjustment_Ratio"]
    new_first = new_data[new_data["Date"] >= transition_date]

    new_ratio = (
        new_first.iloc[0]["Adjustment_Ratio"]
        if not new_first.empty else np.nan
    )

    transition_ratio_audit.append({
        "Old_Symbol": old_symbol,
        "New_Symbol": new_symbol,
        "Transition_Date": transition_date,
        "Old_Last_Adjustment_Ratio": old_ratio,
        "New_First_Adjustment_Ratio": new_ratio,
        "Ratio_Change": (
            new_ratio / old_ratio
            if pd.notna(new_ratio) and old_ratio != 0
            else np.nan
        )
    })

transition_ratio_audit_df = pd.DataFrame(transition_ratio_audit)

display(transition_ratio_audit_df.round(4))


# ========================= CELL 90 =========================
transition_price_audit = []

for old_symbol, new_symbol in ticker_mapping.items():

    old_data = (
        normalized_prices[
            normalized_prices["Original_Symbol"] == old_symbol
        ].sort_values("Date")
    )

    new_data = (
        normalized_prices[
            normalized_prices["Original_Symbol"] == new_symbol
        ].sort_values("Date")
    )

    old_last = old_data.iloc[-1]
    new_first = new_data.iloc[0]

    transition_price_audit.append({
        "Old_Symbol": old_symbol,
        "New_Symbol": new_symbol,
        "Old_Last_Date": old_last["Date"],
        "New_First_Date": new_first["Date"],
        "Old_Last_Adjusted_Close": old_last["Close"],
        "New_First_Adjusted_Close": new_first["Close"],
        "New_First_Prev_Close": new_first["Prev Close"],
        "New_Close_vs_Old_Close": (
            new_first["Close"] / old_last["Close"]
        ),
        "New_PrevClose_vs_Old_Close": (
            new_first["Prev Close"] / old_last["Close"]
        )
    })

transition_price_audit_df = pd.DataFrame(transition_price_audit)

display(
    transition_price_audit_df.round(4)
)


# ========================= CELL 91 =========================
scale_change_pairs = [
    ("INFOSYSTCH", "INFY"),
    ("UTIBANK", "AXISBANK"),
    ("BAJAUTOFIN", "BAJFINANCE")
]

for old_symbol, new_symbol in scale_change_pairs:

    print(f"\n{'=' * 65}")
    print(f"{old_symbol} → {new_symbol}")
    print("=" * 65)

    old_rows = (
        normalized_prices[
            normalized_prices["Original_Symbol"] == old_symbol
        ]
        .sort_values("Date")
        .tail(3)
    )

    new_rows = (
        normalized_prices[
            normalized_prices["Original_Symbol"] == new_symbol
        ]
        .sort_values("Date")
        .head(3)
    )

    display(
        pd.concat([old_rows, new_rows])
        [["Date", "Original_Symbol", "Symbol",
          "Prev Close", "Open", "High", "Low", "Close"]]
        .reset_index(drop=True)
        .round(4)
    )


# ========================= CELL 92 =========================
transition_dates = {
    "INFY": pd.Timestamp("2011-06-29"),
    "AXISBANK": pd.Timestamp("2007-08-16"),
    "BAJFINANCE": pd.Timestamp("2010-09-29")
}

events_path = PROJECT_ROOT / "data" / "processed" / "corporate_action_events.csv"
corporate_events = pd.read_csv(events_path)
corporate_events["Date"] = pd.to_datetime(corporate_events["Date"])

for symbol, transition_date in transition_dates.items():

    print(f"\n{'=' * 60}")
    print(f"{symbol} — transition date: {transition_date.date()}")
    print("=" * 60)

    nearby_events = corporate_events[
        (corporate_events["Symbol"] == symbol)
        & (
            corporate_events["Date"].between(
                transition_date - pd.Timedelta(days=30),
                transition_date + pd.Timedelta(days=30)
            )
        )
    ].sort_values("Date")

    if nearby_events.empty:
        print("No registered corporate-action event within 30 days.")
    else:
        display(nearby_events)


# ========================= CELL 93 =========================
symbols_to_check = ["INFY", "AXISBANK", "BAJFINANCE"]

event_check = (
    corporate_events[
        corporate_events["Symbol"].isin(symbols_to_check)
    ]
    .sort_values(["Symbol", "Date"])
    [["Date", "Symbol", "Factor", "Action", "Verification"]]
    .reset_index(drop=True)
)

display(event_check)


# ========================= CELL 94 =========================
audit_path = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "corporate_action_adjustment_audit.csv"
)

adjustment_audit = pd.read_csv(audit_path)
adjustment_audit["Date"] = pd.to_datetime(
    adjustment_audit["Date"]
)

focus_symbols = ["INFY", "AXISBANK", "BAJFINANCE"]

focus_audit = (
    adjustment_audit[
        adjustment_audit["Symbol"].isin(focus_symbols)
    ]
    .sort_values(["Symbol", "Date"])
    .reset_index(drop=True)
)

display(focus_audit)



# ========================= CELL 95 =========================
transition_event_check = []

for old_symbol, new_symbol in ticker_mapping.items():

    if new_symbol not in ["INFY", "AXISBANK", "BAJFINANCE"]:
        continue

    old_ratios = comparison[
        comparison["Symbol"] == old_symbol
    ].sort_values("Date")

    new_ratios = comparison[
        comparison["Symbol"] == new_symbol
    ].sort_values("Date")

    transition_event_check.append({
        "Old_Symbol": old_symbol,
        "New_Symbol": new_symbol,
        "Old_First_Date": old_ratios["Date"].min(),
        "Old_Last_Date": old_ratios["Date"].max(),
        "Old_First_Ratio": old_ratios.iloc[0]["Adjustment_Ratio"],
        "Old_Last_Ratio": old_ratios.iloc[-1]["Adjustment_Ratio"],
        "New_First_Date": new_ratios["Date"].min(),
        "New_Last_Date": new_ratios["Date"].max(),
        "New_First_Ratio": new_ratios.iloc[0]["Adjustment_Ratio"],
        "New_Last_Ratio": new_ratios.iloc[-1]["Adjustment_Ratio"]
    })

transition_event_check_df = pd.DataFrame(transition_event_check)

display(transition_event_check_df)


# ========================= CELL 96 =========================
from pathlib import Path

script_path = PROJECT_ROOT / "src"

print("Adjustment-related Python files:")

for file in sorted(script_path.rglob("*.py")):
    if any(
        word in file.name.lower()
        for word in ["adjust", "corporate", "price", "clean"]
    ):
        print(file)


# ========================= CELL 97 =========================
adjustment_script = (
    PROJECT_ROOT
    / "src"
    / "adjust_prices_for_corporate_actions.py"
)

print(adjustment_script.read_text(encoding="utf-8"))


# ========================= CELL 98 =========================
from datetime import datetime
import shutil

backup_dir = PROJECT_ROOT / "data" / "processed" / "backup"
backup_dir.mkdir(parents=True, exist_ok=True)

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

script_backup = backup_dir / f"adjust_prices_for_corporate_actions_{timestamp}.py"
data_backup = backup_dir / f"nifty50_adjusted_prices_{timestamp}.csv"

shutil.copy2(adjustment_script, script_backup)
shutil.copy2(adjusted_path, data_backup)

print("Backup completed:")
print(script_backup)
print(data_backup)
print("Script backup exists:", script_backup.exists())
print("Dataset backup exists:", data_backup.exists())


# ========================= CELL 99 =========================
# Canonical ticker -> historical ticker aliases
company_aliases = {
    "HINDUNILVR": ["HINDLEVER"],
    "HEROMOTOCO": ["HEROHONDA"],
    "HINDALCO": ["HINDALC0"],
    "INFY": ["INFOSYSTCH"],
    "AXISBANK": ["UTIBANK"],
    "TATASTEEL": ["TISCO"],
    "BAJFINANCE": ["BAJAUTOFIN"],
}

alias_count_audit = []

for event in corporate_events.itertuples(index=False):

    canonical_symbol = event.Symbol
    event_date = event.Date

    aliases = company_aliases.get(canonical_symbol, [])
    company_symbols = [canonical_symbol] + aliases

    ticker_only_count = int(
        (
            (prices["Symbol"] == canonical_symbol)
            & (prices["Date"] < event_date)
        ).sum()
    )

    company_history_count = int(
        (
            prices["Symbol"].isin(company_symbols)
            & (prices["Date"] < event_date)
        ).sum()
    )

    alias_count_audit.append({
        "Event_Date": event_date,
        "Symbol": canonical_symbol,
        "Factor": event.Factor,
        "Ticker_Only_Rows": ticker_only_count,
        "Company_History_Rows": company_history_count,
        "Additional_Alias_Rows": (
            company_history_count - ticker_only_count
        )
    })

alias_count_audit_df = pd.DataFrame(alias_count_audit)

display(
    alias_count_audit_df[
        alias_count_audit_df["Additional_Alias_Rows"] > 0
    ].sort_values(["Symbol", "Event_Date"])
)


# ========================= CELL 100 =========================
event_symbol_check = (
    corporate_events.groupby("Symbol")
    .agg(
        Event_Count=("Date", "count"),
        First_Event=("Date", "min"),
        Last_Event=("Date", "max")
    )
    .reset_index()
    .sort_values("Symbol")
)

display(event_symbol_check)


# ========================= CELL 101 =========================
import subprocess
import sys

result = subprocess.run(
    [sys.executable, str(adjustment_script)],
    capture_output=True,
    text=True
)

print(result.stdout)

if result.stderr:
    print("STDERR:")
    print(result.stderr)

print("Return code:", result.returncode)


# ========================= CELL 102 =========================
original_df = pd.read_csv(
    PROJECT_ROOT / "data" / "processed" / "nifty50_cleaned.csv"
)

adjusted_df = pd.read_csv(
    PROJECT_ROOT / "data" / "processed" / "nifty50_adjusted_prices.csv"
)

original_df["Date"] = pd.to_datetime(original_df["Date"])
adjusted_df["Date"] = pd.to_datetime(adjusted_df["Date"])

comparison = original_df[
    ["Date", "Symbol", "Close"]
].merge(
    adjusted_df[["Date", "Symbol", "Close"]],
    on=["Date", "Symbol"],
    how="inner",
    suffixes=("_Original", "_Adjusted"),
    validate="one_to_one"
)

comparison["Adjustment_Ratio"] = (
    comparison["Close_Original"] / comparison["Close_Adjusted"]
)

print("Original rows:", len(original_df))
print("Adjusted rows:", len(adjusted_df))
print("Matched comparison rows:", len(comparison))
print("Duplicate Date-Symbol rows:", adjusted_df.duplicated(["Date", "Symbol"]).sum())
print("Missing adjusted Close values:", adjusted_df["Close"].isna().sum())

print("\nAdjustment ratios at ticker transitions:")

for old_symbol, new_symbol in [
    ("INFOSYSTCH", "INFY"),
    ("UTIBANK", "AXISBANK"),
    ("BAJAUTOFIN", "BAJFINANCE"),
]:
    old_rows = comparison[comparison["Symbol"] == old_symbol].sort_values("Date")
    new_rows = comparison[comparison["Symbol"] == new_symbol].sort_values("Date")

    print(
        f"{old_symbol} → {new_symbol}: "
        f"old ticker final ratio={old_rows.iloc[-1]['Adjustment_Ratio']:.4f}, "
        f"new ticker first ratio={new_rows.iloc[0]['Adjustment_Ratio']:.4f}"
    )


# ========================= CELL 103 =========================
transitions = [
    ("INFOSYSTCH", "INFY"),
    ("UTIBANK", "AXISBANK"),
    ("BAJAUTOFIN", "BAJFINANCE"),
]

for old_symbol, new_symbol in transitions:
    old_original = (
        original_df[original_df["Symbol"] == old_symbol]
        .sort_values("Date")
        .iloc[-1]
    )

    new_original = (
        original_df[original_df["Symbol"] == new_symbol]
        .sort_values("Date")
        .iloc[0]
    )

    old_adjusted = (
        adjusted_df[adjusted_df["Symbol"] == old_symbol]
        .sort_values("Date")
        .iloc[-1]
    )

    new_adjusted = (
        adjusted_df[adjusted_df["Symbol"] == new_symbol]
        .sort_values("Date")
        .iloc[0]
    )

    print(f"\n{old_symbol} → {new_symbol}")
    print("Old ticker final date:", old_original["Date"].date())
    print("New ticker first date:", new_original["Date"].date())

    print(
        "Original Close:",
        round(old_original["Close"], 4),
        "→",
        round(new_original["Close"], 4),
    )

    print(
        "Adjusted Close:",
        round(old_adjusted["Close"], 4),
        "→",
        round(new_adjusted["Close"], 4),
    )

    print(
        "Adjusted price ratio (new / old):",
        round(new_adjusted["Close"] / old_adjusted["Close"], 4),
    )


# ========================= CELL 104 =========================
for old_symbol, new_symbol in transitions:
    print(f"\n{'=' * 65}")
    print(f"{old_symbol} → {new_symbol}")

    transition_date = pd.to_datetime(
        original_df.loc[
            original_df["Symbol"] == new_symbol, "Date"
        ].min()
    )

    start_date = transition_date - pd.Timedelta(days=7)
    end_date = transition_date + pd.Timedelta(days=7)

    old_rows = adjusted_df[
        (adjusted_df["Symbol"] == old_symbol)
        & (adjusted_df["Date"] >= start_date)
        & (adjusted_df["Date"] <= end_date)
    ]

    new_rows = adjusted_df[
        (adjusted_df["Symbol"] == new_symbol)
        & (adjusted_df["Date"] >= start_date)
        & (adjusted_df["Date"] <= end_date)
    ]

    nearby = pd.concat([old_rows, new_rows]).sort_values("Date")

    columns_to_show = [
        col for col in [
            "Date", "Symbol", "Open", "High", "Low",
            "Close", "Prev Close", "Volume"
        ]
        if col in nearby.columns
    ]

    display(nearby[columns_to_show].reset_index(drop=True))


# ========================= CELL 105 =========================
ticker_mapping = {
    "HINDLEVER": "HINDUNILVR",
    "HEROHONDA": "HEROMOTOCO",
    "HINDALC0": "HINDALCO",
    "INFOSYSTCH": "INFY",
    "UTIBANK": "AXISBANK",
    "TISCO": "TATASTEEL",
    "BAJAUTOFIN": "BAJFINANCE",
}

company_df = adjusted_df.copy()

company_df["Date"] = pd.to_datetime(company_df["Date"])
company_df["Original_Symbol"] = company_df["Symbol"]

company_df["Company"] = (
    company_df["Symbol"]
    .replace(ticker_mapping)
)

duplicate_company_dates = company_df[
    company_df.duplicated(["Date", "Company"], keep=False)
].sort_values(["Company", "Date"])

print("Rows in company-level dataset:", len(company_df))
print("Unique company identities:", company_df["Company"].nunique())
print(
    "Duplicate Date-Company rows after ticker normalization:",
    len(duplicate_company_dates)
)

if not duplicate_company_dates.empty:
    display(
        duplicate_company_dates[
            ["Date", "Original_Symbol", "Company", "Close"]
        ].head(20)
    )


# ========================= CELL 106 =========================
company_df = company_df.sort_values(
    ["Company", "Date"]
).reset_index(drop=True)

company_df["Previous_Date"] = (
    company_df.groupby("Company")["Date"].shift(1)
)

company_df["Calendar_Gap_Days"] = (
    company_df["Date"] - company_df["Previous_Date"]
).dt.days

company_df["Log_Return"] = (
    company_df.groupby("Company")["Close"]
    .transform(lambda s: np.log(s / s.shift(1)))
)

# Exclude returns spanning unusually long gaps
company_df.loc[
    company_df["Calendar_Gap_Days"] > 7,
    "Log_Return"
] = np.nan

long_gaps = company_df[
    company_df["Calendar_Gap_Days"] > 7
].copy()

extreme_returns = company_df[
    company_df["Log_Return"].abs() > np.log(1.15)
].copy()

print("Company-level rows:", len(company_df))
print("Companies:", company_df["Company"].nunique())
print("Long gaps (>7 calendar days):", len(long_gaps))
print("Returns exceeding ±15% after gap exclusion:", len(extreme_returns))

print("\nLargest historical gaps:")
display(
    long_gaps[
        ["Company", "Previous_Date", "Date", "Calendar_Gap_Days"]
    ]
    .sort_values("Calendar_Gap_Days", ascending=False)
    .head(15)
)

print("\nLargest remaining absolute returns:")
display(
    extreme_returns[
        ["Date", "Company", "Original_Symbol", "Log_Return"]
    ]
    .assign(
        Return_Pct=lambda x: (np.exp(x["Log_Return"]) - 1) * 100
    )
    .sort_values("Return_Pct", key=lambda s: s.abs(), ascending=False)
    .head(15)
)


# ========================= CELL 107 =========================
company_df["Previous_Adjusted_Close"] = (
    company_df.groupby("Company")["Close"].shift(1)
)

company_df["Close_Return_Pct"] = (
    (company_df["Close"] / company_df["Previous_Adjusted_Close"] - 1) * 100
)

company_df["PrevClose_Field_Difference_Pct"] = (
    (company_df["Prev Close"] / company_df["Previous_Adjusted_Close"] - 1) * 100
)

extreme_check = company_df[
    company_df["Log_Return"].abs() > np.log(1.15)
].copy()

extreme_check["Return_Pct"] = (
    (np.exp(extreme_check["Log_Return"]) - 1) * 100
)

extreme_check = extreme_check.sort_values(
    "Return_Pct",
    key=lambda s: s.abs(),
    ascending=False
)

display(
    extreme_check[
        [
            "Date",
            "Company",
            "Original_Symbol",
            "Previous_Date",
            "Previous_Adjusted_Close",
            "Close",
            "Prev Close",
            "Close_Return_Pct",
            "PrevClose_Field_Difference_Pct",
        ]
    ].head(25).round(4)
)


# ========================= CELL 108 =========================
events_path = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "corporate_action_events.csv"
)

events_df = pd.read_csv(events_path)

print("Corporate-action event register columns:")
print(events_df.columns.tolist())

print("\nSample event records:")
display(events_df.head(10))

print("\nLargest extreme-return dates to investigate:")
display(
    extreme_check[
        [
            "Date",
            "Company",
            "Original_Symbol",
            "Previous_Adjusted_Close",
            "Close",
            "Return_Pct",
        ]
    ]
    .head(25)
    .reset_index(drop=True)
)


# ========================= CELL 109 =========================
events_match = events_df.copy()

events_match["Date"] = pd.to_datetime(events_match["Date"])
events_match["Company"] = events_match["Symbol"].replace(ticker_mapping)

extreme_events = extreme_check.copy()
extreme_events["Date"] = pd.to_datetime(extreme_events["Date"])

matches = []

for _, ret in extreme_events.iterrows():
    company_events = events_match[
        events_match["Company"] == ret["Company"]
    ].copy()

    if company_events.empty:
        continue

    company_events["Days_From_Return"] = (
        company_events["Date"] - ret["Date"]
    ).dt.days

    nearby_events = company_events[
        company_events["Days_From_Return"].abs() <= 5
    ]

    for _, event in nearby_events.iterrows():
        observed_ratio = (
            ret["Close"] / ret["Previous_Adjusted_Close"]
        )

        matches.append({
            "Return_Date": ret["Date"],
            "Company": ret["Company"],
            "Return_Pct": ret["Return_Pct"],
            "Observed_Price_Ratio": observed_ratio,
            "Event_Date": event["Date"],
            "Event_Symbol": event["Symbol"],
            "Days_From_Return": event["Days_From_Return"],
            "Event_Factor": event["Factor"],
            "Expected_Split_Ratio": 1 / event["Factor"],
            "Action": event["Action"],
            "Verification": event["Verification"],
        })

event_matches_df = pd.DataFrame(matches)

print("Extreme returns:", len(extreme_events))
print("Extreme returns with an event within ±5 days:",
      event_matches_df["Return_Date"].nunique()
      if not event_matches_df.empty else 0)

if not event_matches_df.empty:
    event_matches_df["Ratio_Match_Error"] = (
        event_matches_df["Observed_Price_Ratio"]
        - event_matches_df["Expected_Split_Ratio"]
    ).abs()

    display(
        event_matches_df.sort_values(
            ["Ratio_Match_Error", "Days_From_Return"],
            key=lambda s: s.abs() if s.name == "Days_From_Return" else s
        )
        .head(30)
        .round(4)
    )
else:
    print("No nearby event matches found.")


# ========================= CELL 110 =========================
ratio_candidates = np.array([
    1 / 20, 1 / 10, 1 / 5, 1 / 4, 1 / 3, 1 / 2,
    2 / 3, 3 / 4, 4 / 5, 5 / 6,
    1.5, 2, 3, 4, 5, 10, 20
])

extreme_ratio_check = extreme_check.copy()

extreme_ratio_check["Observed_Ratio"] = (
    extreme_ratio_check["Close"]
    / extreme_ratio_check["Previous_Adjusted_Close"]
)

extreme_ratio_check["Nearest_Scale_Ratio"] = (
    extreme_ratio_check["Observed_Ratio"].apply(
        lambda ratio: ratio_candidates[
            np.argmin(np.abs(np.log(ratio_candidates / ratio)))
        ]
    )
)

extreme_ratio_check["Scale_Ratio_Error_Pct"] = (
    (
        extreme_ratio_check["Observed_Ratio"]
        / extreme_ratio_check["Nearest_Scale_Ratio"]
    ) - 1
) * 100

extreme_ratio_check["Likely_Scale_Event"] = (
    extreme_ratio_check["Scale_Ratio_Error_Pct"].abs() <= 5
)

print(
    "Extreme returns close to a common scale ratio (within 5%):",
    extreme_ratio_check["Likely_Scale_Event"].sum(),
    "of",
    len(extreme_ratio_check)
)

print("\nMost frequent observed ratio clusters:")
display(
    extreme_ratio_check[
        extreme_ratio_check["Likely_Scale_Event"]
    ]
    .groupby("Nearest_Scale_Ratio")
    .agg(
        Count=("Observed_Ratio", "size"),
        Median_Observed_Ratio=("Observed_Ratio", "median"),
        Median_Error_Pct=("Scale_Ratio_Error_Pct", "median"),
    )
    .sort_values("Count", ascending=False)
    .round(4)
)

print("\nExtreme returns not close to a common scale ratio:")
display(
    extreme_ratio_check[
        ~extreme_ratio_check["Likely_Scale_Event"]
    ][
        [
            "Date",
            "Company",
            "Original_Symbol",
            "Observed_Ratio",
            "Return_Pct",
        ]
    ]
    .sort_values("Return_Pct", key=lambda s: s.abs(), ascending=False)
    .head(20)
    .round(4)
)


# ========================= CELL 111 =========================
# Inspect the largest negative returns in both original and adjusted data

largest_drops = (
    extreme_check[extreme_check["Return_Pct"] < -30]
    .sort_values("Return_Pct")
    .head(20)
    .copy()
)

original_prices = original_df[
    ["Date", "Symbol", "Close", "Prev Close"]
].rename(
    columns={
        "Close": "Original_Close",
        "Prev Close": "Original_Prev_Close",
    }
)

adjusted_prices = adjusted_df[
    ["Date", "Symbol", "Close", "Prev Close"]
].rename(
    columns={
        "Close": "Adjusted_Close",
        "Prev Close": "Adjusted_Prev_Close",
    }
)

drop_audit = largest_drops.merge(
    original_prices,
    left_on=["Date", "Original_Symbol"],
    right_on=["Date", "Symbol"],
    how="left",
    validate="one_to_one",
).drop(columns="Symbol")

drop_audit = drop_audit.merge(
    adjusted_prices,
    left_on=["Date", "Original_Symbol"],
    right_on=["Date", "Symbol"],
    how="left",
    validate="one_to_one",
).drop(columns="Symbol")

drop_audit["Source_Close_Ratio"] = (
    drop_audit["Original_Close"]
    / drop_audit["Original_Prev_Close"]
)

drop_audit["Adjusted_Close_Ratio"] = (
    drop_audit["Adjusted_Close"]
    / drop_audit["Adjusted_Prev_Close"]
)

display(
    drop_audit[
        [
            "Date",
            "Company",
            "Original_Symbol",
            "Original_Prev_Close",
            "Original_Close",
            "Source_Close_Ratio",
            "Adjusted_Prev_Close",
            "Adjusted_Close",
            "Adjusted_Close_Ratio",
        ]
    ]
    .head(20)
    .round(4)
)


# ========================= CELL 112 =========================
largest_drops = (
    extreme_check[extreme_check["Return_Pct"] < -30]
    .sort_values("Return_Pct")
    .head(20)
    .copy()
)

# Keep only the columns needed for this audit
drop_audit = largest_drops[
    [
        "Date",
        "Company",
        "Original_Symbol",
        "Previous_Adjusted_Close",
        "Close",
        "Return_Pct",
    ]
].copy()

# Prepare original source prices with an unambiguous ticker column
original_prices = original_df[
    ["Date", "Symbol", "Close", "Prev Close"]
].rename(
    columns={
        "Symbol": "Original_Symbol",
        "Close": "Original_Close",
        "Prev Close": "Original_Prev_Close",
    }
)

# Prepare adjusted prices with an unambiguous ticker column
adjusted_prices = adjusted_df[
    ["Date", "Symbol", "Close", "Prev Close"]
].rename(
    columns={
        "Symbol": "Original_Symbol",
        "Close": "Adjusted_Close",
        "Prev Close": "Adjusted_Prev_Close",
    }
)

drop_audit = drop_audit.merge(
    original_prices,
    on=["Date", "Original_Symbol"],
    how="left",
    validate="one_to_one",
)

drop_audit = drop_audit.merge(
    adjusted_prices,
    on=["Date", "Original_Symbol"],
    how="left",
    validate="one_to_one",
)

drop_audit["Source_Close_Ratio"] = (
    drop_audit["Original_Close"]
    / drop_audit["Original_Prev_Close"]
)

drop_audit["Adjusted_Close_Ratio"] = (
    drop_audit["Adjusted_Close"]
    / drop_audit["Adjusted_Prev_Close"]
)

display(
    drop_audit[
        [
            "Date",
            "Company",
            "Original_Symbol",
            "Original_Prev_Close",
            "Original_Close",
            "Source_Close_Ratio",
            "Adjusted_Prev_Close",
            "Adjusted_Close",
            "Adjusted_Close_Ratio",
        ]
    ].round(4)
)


# ========================= CELL 113 =========================
largest_drops_raw = (
    extreme_check[extreme_check["Return_Pct"] < -30]
    .sort_values("Return_Pct")
    .head(8)
    .copy()
)

for _, event in largest_drops_raw.iterrows():
    symbol = event["Original_Symbol"]
    event_date = event["Date"]
    previous_date = event["Previous_Date"]

    print(
        f"\n{symbol} | {event_date.date()} "
        f"| Return: {event['Return_Pct']:.2f}%"
    )

    raw_rows = original_df[
        (original_df["Symbol"] == symbol)
        & (original_df["Date"].isin([previous_date, event_date]))
    ].sort_values("Date")

    display(
        raw_rows[
            [
                "Date", "Symbol", "Open", "High", "Low",
                "Close", "Prev Close", "Volume"
            ]
        ].reset_index(drop=True)
    )


# ========================= CELL 114 =========================
print("Corporate-action register columns:")
print(events_df.columns.tolist())

display(events_df.head(15))


# ========================= CELL 115 =========================
from datetime import timedelta

events_df["Date"] = pd.to_datetime(events_df["Date"])

for symbol, date_str in anomaly_events:
    anomaly_date = pd.Timestamp(date_str)

    # Include the original ticker and its normalized company ticker
    mapped_symbol = ticker_mapping.get(symbol)
    possible_symbols = [symbol]

    if mapped_symbol:
        possible_symbols.append(mapped_symbol)

    # Include old ticker aliases if this is a normalized ticker
    possible_symbols += [
        old_symbol
        for old_symbol, new_symbol in ticker_mapping.items()
        if new_symbol == symbol
    ]

    matches = events_df[
        events_df["Symbol"].isin(possible_symbols)
        & events_df["Date"].between(
            anomaly_date - timedelta(days=7),
            anomaly_date + timedelta(days=7)
        )
    ].sort_values("Date")

    print(f"\n{symbol} | Anomaly date: {date_str}")

    if matches.empty:
        print("No matching event in register.")
    else:
        display(matches.reset_index(drop=True))


# ========================= CELL 116 =========================
event_windows = [
    ("SESAGOA", "2008-08-08"),
    ("ITC", "2005-09-21"),
    ("HINDALC0", "2005-08-30"),
    ("HINDLEVER", "2000-07-03"),
    ("MUNDRAPORT", "2010-09-23"),
    ("SUNPHARMA", "2010-11-25"),
    ("CIPLA", "2004-05-11"),
    ("HEROHONDA", "2001-03-12"),
]

original_df["Date"] = pd.to_datetime(original_df["Date"])

for symbol, event_date_str in event_windows:
    event_date = pd.Timestamp(event_date_str)

    rows = original_df[
        (original_df["Symbol"] == symbol)
        & original_df["Date"].between(
            event_date - pd.Timedelta(days=4),
            event_date + pd.Timedelta(days=4)
        )
    ].sort_values("Date")

    print(f"\n{symbol} | Verified ex-date: {event_date.date()}")
    display(
        rows[
            ["Date", "Symbol", "Open", "High", "Low", "Close", "Prev Close"]
        ].reset_index(drop=True)
    )


# ========================= CELL 117 =========================
from datetime import datetime
from pathlib import Path
import pandas as pd

register_path = PROJECT_ROOT / "data" / "processed" / "corporate_action_events.csv"
backup_dir = PROJECT_ROOT / "data" / "processed" / "backup"
backup_dir.mkdir(parents=True, exist_ok=True)

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
backup_path = backup_dir / f"corporate_action_events_before_missing_events_{timestamp}.csv"

# Back up the current register before changing it
events_df.to_csv(backup_path, index=False)

missing_events = pd.DataFrame([
    {
        "Date": "2008-08-08",
        "Symbol": "SESAGOA",
        "Factor": 20.0,
        "Action": "10:1 split + 1:1 bonus; official ex-date 2008-08-08",
        "Verification": "Verified - corporate action and source price-scale transition"
    },
    {
        "Date": "2005-09-21",
        "Symbol": "ITC",
        "Factor": 15.0,
        "Action": "10:1 split + 1:2 bonus; official ex-date 2005-09-21",
        "Verification": "Verified - corporate action and source price-scale transition"
    },
    {
        "Date": "2005-08-30",
        "Symbol": "HINDALC0",
        "Factor": 10.0,
        "Action": "10:1 split; official ex-date 2005-08-30",
        "Verification": "Verified - corporate action and source price-scale transition"
    },
    {
        "Date": "2000-07-05",
        "Symbol": "HINDLEVER",
        "Factor": 10.0,
        "Action": "10:1 split; official ex-date 2000-07-03; source scale transition 2000-07-05",
        "Verification": "Verified - corporate action; source transition date aligned"
    },
    {
        "Date": "2010-09-23",
        "Symbol": "MUNDRAPORT",
        "Factor": 5.0,
        "Action": "5:1 split; official ex-date 2010-09-23",
        "Verification": "Verified - corporate action and source price-scale transition"
    },
    {
        "Date": "2010-11-25",
        "Symbol": "SUNPHARMA",
        "Factor": 5.0,
        "Action": "5:1 split; official ex-date 2010-11-25",
        "Verification": "Verified - corporate action and source price-scale transition"
    },
    {
        "Date": "2004-05-12",
        "Symbol": "CIPLA",
        "Factor": 5.0,
        "Action": "10:2 split; official ex-date 2004-05-11; source scale transition 2004-05-12",
        "Verification": "Verified - corporate action; source transition date aligned"
    },
    {
        "Date": "2001-03-14",
        "Symbol": "HEROHONDA",
        "Factor": 5.0,
        "Action": "10:2 split; official ex-date 2001-03-12; source scale transition 2001-03-14",
        "Verification": "Verified - corporate action; source transition date aligned"
    },
])

events_df["Date"] = pd.to_datetime(events_df["Date"])
missing_events["Date"] = pd.to_datetime(missing_events["Date"])

existing_keys = set(zip(events_df["Date"], events_df["Symbol"]))

to_add = missing_events[
    ~missing_events.apply(
        lambda row: (row["Date"], row["Symbol"]) in existing_keys,
        axis=1
    )
].copy()

events_df = pd.concat([events_df, to_add], ignore_index=True)
events_df = events_df.sort_values(["Date", "Symbol"]).reset_index(drop=True)

events_df.to_csv(register_path, index=False)

print(f"Added events: {len(to_add)}")
print(f"Backup created: {backup_path}")
print(f"Updated register: {register_path}")

display(to_add)


# ========================= CELL 118 =========================
from datetime import datetime
from pathlib import Path
import shutil

processed_dir = PROJECT_ROOT / "data" / "processed"
backup_dir = processed_dir / "backup"
backup_dir.mkdir(parents=True, exist_ok=True)

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

files_to_backup = [
    processed_dir / "nifty50_adjusted_prices.csv",
    processed_dir / "corporate_action_adjustment_audit.csv",
]

for source_path in files_to_backup:
    if source_path.exists():
        backup_path = backup_dir / f"{source_path.stem}_{timestamp}{source_path.suffix}"
        shutil.copy2(source_path, backup_path)
        print(f"Backed up: {backup_path.name}")
    else:
        print(f"Not found: {source_path.name}")


# ========================= CELL 119 =========================
import runpy

script_path = PROJECT_ROOT / "src" / "adjust_prices_for_corporate_actions.py"

print(f"Running adjustment script: {script_path}")
runpy.run_path(str(script_path), run_name="__main__")


# ========================= CELL 120 =========================
adjusted_check = pd.read_csv(
    PROJECT_ROOT / "data" / "processed" / "nifty50_adjusted_prices.csv",
    parse_dates=["Date"]
)

original_check = pd.read_csv(
    PROJECT_ROOT / "data" / "processed" / "nifty50_cleaned.csv",
    parse_dates=["Date"]
)

print("Original rows:", len(original_check))
print("Adjusted rows:", len(adjusted_check))
print(
    "Duplicate Date-Symbol rows:",
    adjusted_check.duplicated(["Date", "Symbol"]).sum()
)
print("Missing adjusted Close:", adjusted_check["Close"].isna().sum())

checks = [
    ("SESAGOA", "2008-08-08"),
    ("ITC", "2005-09-21"),
    ("HINDALC0", "2005-08-30"),
    ("HINDLEVER", "2000-07-05"),
    ("MUNDRAPORT", "2010-09-23"),
    ("SUNPHARMA", "2010-11-25"),
    ("CIPLA", "2004-05-12"),
    ("HEROHONDA", "2001-03-14"),
]

for symbol, date_str in checks:
    event_date = pd.Timestamp(date_str)

    rows = adjusted_check[
        (adjusted_check["Symbol"] == symbol)
        & adjusted_check["Date"].isin([
            event_date - pd.Timedelta(days=1),
            event_date
        ])
    ].sort_values("Date")

    print(f"\n{symbol} | {date_str}")

    if len(rows) != 2:
        print("Could not find both adjacent trading rows.")
        display(rows[["Date", "Symbol", "Close"]])
        continue

    previous_close = rows.iloc[0]["Close"]
    event_close = rows.iloc[1]["Close"]
    return_pct = (event_close / previous_close - 1) * 100

    print(f"Previous adjusted close: {previous_close:.4f}")
    print(f"Event adjusted close:    {event_close:.4f}")
    print(f"Adjusted event return:   {return_pct:.2f}%")


# ========================= CELL 121 =========================
company_df = adjusted_check.copy()

company_df["Original_Symbol"] = company_df["Symbol"]
company_df["Company"] = company_df["Symbol"].replace(ticker_mapping)

company_df = company_df.sort_values(
    ["Company", "Date"]
).reset_index(drop=True)

company_df["Previous_Date"] = (
    company_df.groupby("Company")["Date"].shift(1)
)

company_df["Calendar_Gap_Days"] = (
    company_df["Date"] - company_df["Previous_Date"]
).dt.days

company_df["Log_Return"] = (
    company_df.groupby("Company")["Close"]
    .transform(lambda s: np.log(s / s.shift(1)))
)

# Exclude returns across long gaps from daily volatility calculations
company_df.loc[
    company_df["Calendar_Gap_Days"] > 7,
    "Log_Return"
] = np.nan

company_df["Return_Pct"] = (
    np.exp(company_df["Log_Return"]) - 1
) * 100

extreme_check = company_df[
    company_df["Return_Pct"].abs() > 15
].copy()

print("Rows in return analysis:", len(company_df))
print("Returns exceeding ±15%:", len(extreme_check))
print("Extreme positive returns:", (extreme_check["Return_Pct"] > 15).sum())
print("Extreme negative returns:", (extreme_check["Return_Pct"] < -15).sum())

display(
    extreme_check.sort_values("Return_Pct").head(25)[
        [
            "Date", "Original_Symbol", "Company",
            "Calendar_Gap_Days", "Return_Pct"
        ]
    ].reset_index(drop=True)
)


# ========================= CELL 122 =========================
# Calculate close-to-close ratios from the adjusted dataset
company_df["Previous_Close"] = (
    company_df.groupby("Company")["Close"].shift(1)
)

company_df["Close_Ratio"] = (
    company_df["Close"] / company_df["Previous_Close"]
)

# Common price-scale ratios to investigate (not automatic corrections)
candidate_ratios = [
    0.10, 0.20, 0.25, 1/3, 0.40, 0.50, 2/3, 0.75,
    1.25, 1.50, 2.00, 3.00, 4.00, 5.00, 10.00
]

negative_extremes = (
    extreme_check[extreme_check["Return_Pct"] < -15]
    .copy()
)

negative_extremes["Close_Ratio"] = (
    negative_extremes["Close"]
    / negative_extremes["Previous_Adjusted_Close"]
)

negative_extremes["Nearest_Candidate_Ratio"] = (
    negative_extremes["Close_Ratio"].apply(
        lambda ratio: min(
            candidate_ratios,
            key=lambda candidate: abs(ratio - candidate)
        )
    )
)

negative_extremes["Ratio_Distance"] = (
    negative_extremes["Close_Ratio"]
    - negative_extremes["Nearest_Candidate_Ratio"]
).abs()

print("Negative returns beyond -15%:", len(negative_extremes))
print(
    "Within 0.02 of a common scale ratio:",
    (negative_extremes["Ratio_Distance"] <= 0.02).sum()
)

display(
    negative_extremes.sort_values("Return_Pct").head(30)[
        [
            "Date", "Original_Symbol", "Company",
            "Return_Pct", "Close_Ratio",
            "Nearest_Candidate_Ratio", "Ratio_Distance"
        ]
    ].reset_index(drop=True)
)


# ========================= CELL 123 =========================
# Rebuild the negative-extreme table from company_df
negative_extremes = company_df[
    company_df["Return_Pct"] < -15
].copy()

# Use the actual previous-close column
negative_extremes["Close_Ratio"] = (
    negative_extremes["Close"]
    / negative_extremes["Previous_Close"]
)

candidate_ratios = [
    0.10, 0.20, 0.25, 1/3, 0.40, 0.50, 2/3, 0.75,
    1.25, 1.50, 2.00, 3.00, 4.00, 5.00, 10.00
]

negative_extremes["Nearest_Candidate_Ratio"] = (
    negative_extremes["Close_Ratio"].apply(
        lambda ratio: min(
            candidate_ratios,
            key=lambda candidate: abs(ratio - candidate)
        )
    )
)

negative_extremes["Ratio_Distance"] = (
    negative_extremes["Close_Ratio"]
    - negative_extremes["Nearest_Candidate_Ratio"]
).abs()

print("Negative returns beyond -15%:", len(negative_extremes))
print(
    "Within 0.02 of a common scale ratio:",
    (negative_extremes["Ratio_Distance"] <= 0.02).sum()
)

display(
    negative_extremes.sort_values("Return_Pct").head(30)[
        [
            "Date", "Original_Symbol", "Company",
            "Return_Pct", "Close_Ratio",
            "Nearest_Candidate_Ratio", "Ratio_Distance"
        ]
    ].reset_index(drop=True)
)


# ========================= CELL 124 =========================
# Inspect all extreme returns, both positive and negative
all_extremes = company_df[
    company_df["Return_Pct"].abs() > 15
].copy()

all_extremes["Close_Ratio"] = (
    all_extremes["Close"] / all_extremes["Previous_Close"]
)

candidate_ratios = [
    0.10, 0.20, 0.25, 1/3, 0.40, 0.50, 2/3, 0.75,
    1.25, 1.50, 2.00, 3.00, 4.00, 5.00, 10.00
]

all_extremes["Nearest_Candidate_Ratio"] = (
    all_extremes["Close_Ratio"].apply(
        lambda ratio: min(
            candidate_ratios,
            key=lambda candidate: abs(ratio - candidate)
        )
    )
)

all_extremes["Ratio_Distance"] = (
    all_extremes["Close_Ratio"]
    - all_extremes["Nearest_Candidate_Ratio"]
).abs()

scale_candidates = all_extremes[
    all_extremes["Ratio_Distance"] <= 0.02
].copy()

print("All extreme returns:", len(all_extremes))
print("Near common scale ratios:", len(scale_candidates))

print("\nCounts by closest candidate ratio:")
display(
    scale_candidates.groupby("Nearest_Candidate_Ratio")
    .size()
    .sort_values(ascending=False)
    .rename("Count")
    .to_frame()
)

print("\nCandidate events, closest matches first:")
display(
    scale_candidates.sort_values("Ratio_Distance").head(60)[
        [
            "Date", "Original_Symbol", "Company",
            "Return_Pct", "Close_Ratio",
            "Nearest_Candidate_Ratio", "Ratio_Distance"
        ]
    ].reset_index(drop=True)
)


# ========================= CELL 125 =========================
from pathlib import Path
import pandas as pd

events_path = PROJECT_ROOT / "data" / "processed" / "corporate_action_events.csv"

events_df = pd.read_csv(events_path)

print("Corporate-action register columns:")
print(events_df.columns.tolist())

print("\nRegister sample:")
display(events_df.head(10))

print("\nCandidate extreme events grouped by date:")
display(
    scale_candidates.groupby("Date")
    .agg(
        Candidate_Count=("Company", "size"),
        Companies=("Company", lambda s: ", ".join(sorted(set(s)))),
        Median_Return_Pct=("Return_Pct", "median")
    )
    .sort_values("Candidate_Count", ascending=False)
    .head(20)
)


# ========================= CELL 126 =========================
# Normalize dates and company identities in the corporate-action register
events_df["Date"] = pd.to_datetime(events_df["Date"])
events_df["Register_Company"] = (
    events_df["Symbol"].astype(str).replace(ticker_mapping)
)

candidate_rows = []
matched_rows = []

for _, candidate in scale_candidates.iterrows():
    candidate_date = pd.to_datetime(candidate["Date"])
    candidate_company = candidate["Company"]

    same_company = events_df[
        events_df["Register_Company"] == candidate_company
    ].copy()

    if same_company.empty:
        candidate_rows.append({
            "Date": candidate_date,
            "Original_Symbol": candidate["Original_Symbol"],
            "Company": candidate_company,
            "Return_Pct": candidate["Return_Pct"],
            "Close_Ratio": candidate["Close_Ratio"],
            "Nearest_Candidate_Ratio": candidate["Nearest_Candidate_Ratio"],
            "Register_Match": "No company match in register"
        })
        continue

    same_company["Days_From_Candidate"] = (
        same_company["Date"] - candidate_date
    ).dt.days

    nearby = same_company[
        same_company["Days_From_Candidate"].abs() <= 5
    ].copy()

    if nearby.empty:
        candidate_rows.append({
            "Date": candidate_date,
            "Original_Symbol": candidate["Original_Symbol"],
            "Company": candidate_company,
            "Return_Pct": candidate["Return_Pct"],
            "Close_Ratio": candidate["Close_Ratio"],
            "Nearest_Candidate_Ratio": candidate["Nearest_Candidate_Ratio"],
            "Register_Match": "No register event within ±5 days"
        })
    else:
        for _, event in nearby.iterrows():
            matched_rows.append({
                "Candidate_Date": candidate_date,
                "Original_Symbol": candidate["Original_Symbol"],
                "Company": candidate_company,
                "Return_Pct": candidate["Return_Pct"],
                "Close_Ratio": candidate["Close_Ratio"],
                "Register_Date": event["Date"],
                "Register_Symbol": event["Symbol"],
                "Factor": event["Factor"],
                "Days_From_Candidate": event["Days_From_Candidate"],
                "Action": event["Action"],
                "Verification": event["Verification"]
            })

print("Scale-ratio candidates:", len(scale_candidates))
print("Candidates with nearby register events:", len(matched_rows))
print("Candidates without nearby register events:", len(candidate_rows))

print("\nMatches to existing corporate-action register:")
display(
    pd.DataFrame(matched_rows)
    .sort_values(["Candidate_Date", "Company"])
    .reset_index(drop=True)
)

print("\nCandidates without nearby register entries:")
display(
    pd.DataFrame(candidate_rows)
    .sort_values("Return_Pct")
    .reset_index(drop=True)
)


# ========================= CELL 127 =========================
# Safely display results even if one list is empty
if matched_rows:
    print("Matches to existing corporate-action register:")
    display(
        pd.DataFrame(matched_rows)
        .sort_values(["Candidate_Date", "Company"])
        .reset_index(drop=True)
    )
else:
    print("No nearby register matches were found.")

if candidate_rows:
    unmatched_df = pd.DataFrame(candidate_rows)

    print("\nUnmatched scale-ratio candidates:", len(unmatched_df))

    display(
        unmatched_df.sort_values("Ratio_Distance").head(20)[
            [
                "Date", "Original_Symbol", "Company",
                "Return_Pct", "Close_Ratio",
                "Nearest_Candidate_Ratio", "Register_Match"
            ]
        ].reset_index(drop=True)
    )
else:
    print("No unmatched candidates.")


# ========================= CELL 128 =========================
display(
    scale_candidates.sort_values("Ratio_Distance").head(25)[
        [
            "Date",
            "Original_Symbol",
            "Company",
            "Return_Pct",
            "Close_Ratio",
            "Nearest_Candidate_Ratio",
            "Ratio_Distance"
        ]
    ].reset_index(drop=True)
)


# ========================= CELL 129 =========================
from pathlib import Path
import pandas as pd
import numpy as np

source_path = PROJECT_ROOT / "data" / "processed" / "nifty50_cleaned.csv"
source_df = pd.read_csv(source_path, parse_dates=["Date"])

# Normalize ticker history to company identities
source_df["Company"] = source_df["Symbol"].astype(str).replace(ticker_mapping)
source_df = source_df.sort_values(["Company", "Date"]).reset_index(drop=True)

# Identify the source Prev Close column without assuming capitalization
prev_close_col = next(
    col for col in source_df.columns
    if col.strip().lower() == "prev close"
)

close_col = next(
    col for col in source_df.columns
    if col.strip().lower() == "close"
)

candidates_to_check = (
    scale_candidates.sort_values("Ratio_Distance").head(25)
)

inspection_rows = []

for _, candidate in candidates_to_check.iterrows():
    event_date = pd.to_datetime(candidate["Date"])
    company = candidate["Company"]
    symbol = candidate["Original_Symbol"]

    company_history = source_df[
        source_df["Company"] == company
    ].sort_values("Date")

    current_rows = company_history[
        (company_history["Date"] == event_date)
        & (company_history["Symbol"] == symbol)
    ]

    if current_rows.empty:
        current_rows = company_history[
            company_history["Date"] == event_date
        ]

    if current_rows.empty:
        continue

    current = current_rows.iloc[0]

    previous_rows = company_history[
        company_history["Date"] < event_date
    ]

    if previous_rows.empty:
        continue

    previous = previous_rows.iloc[-1]

    raw_close = pd.to_numeric(current[close_col], errors="coerce")
    source_prev_close = pd.to_numeric(
        current[prev_close_col], errors="coerce"
    )
    previous_row_close = pd.to_numeric(
        previous[close_col], errors="coerce"
    )

    inspection_rows.append({
        "Date": event_date,
        "Symbol": symbol,
        "Company": company,
        "Return_Pct": candidate["Return_Pct"],
        "Candidate_Ratio": candidate["Close_Ratio"],
        "Source_Prev_Close": source_prev_close,
        "Source_Close": raw_close,
        "Source_Close_Ratio": (
            raw_close / previous_row_close
            if previous_row_close and pd.notna(previous_row_close)
            else np.nan
        ),
        "Previous_Row_Date": previous["Date"],
        "Previous_Row_Symbol": previous["Symbol"],
        "Previous_Row_Close": previous_row_close,
        "Previous_Row_Gap_Days": (
            event_date - previous["Date"]
        ).days
    })

inspection_df = pd.DataFrame(inspection_rows)

print("Raw source events inspected:", len(inspection_df))

display(
    inspection_df.sort_values("Return_Pct").reset_index(drop=True)
)


# ========================= CELL 130 =========================
register_path = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "corporate_action_events.csv"
)

events_df = pd.read_csv(register_path)
events_df["Date"] = pd.to_datetime(events_df["Date"], errors="coerce")

# Compare raw ticker symbols and dates directly
register_matches = []

for _, candidate in inspection_df.iterrows():
    event_date = pd.to_datetime(candidate["Date"])
    symbol = str(candidate["Symbol"]).strip().upper()

    symbol_events = events_df[
        events_df["Symbol"].astype(str).str.strip().str.upper()
        == symbol
    ].copy()

    symbol_events["Days_From_Candidate"] = (
        symbol_events["Date"] - event_date
    ).dt.days

    nearby = symbol_events[
        symbol_events["Days_From_Candidate"].between(-7, 7)
    ]

    if nearby.empty:
        register_matches.append({
            "Candidate_Date": event_date,
            "Symbol": symbol,
            "Candidate_Ratio": candidate["Candidate_Ratio"],
            "Register_Date": pd.NaT,
            "Factor": np.nan,
            "Action": "NO REGISTER MATCH WITHIN 7 DAYS",
            "Verification": "",
            "Days_From_Candidate": np.nan
        })
    else:
        for _, event in nearby.iterrows():
            register_matches.append({
                "Candidate_Date": event_date,
                "Symbol": symbol,
                "Candidate_Ratio": candidate["Candidate_Ratio"],
                "Register_Date": event["Date"],
                "Factor": event["Factor"],
                "Action": event["Action"],
                "Verification": event["Verification"],
                "Days_From_Candidate": event["Days_From_Candidate"]
            })

register_match_df = pd.DataFrame(register_matches)

display(
    register_match_df.sort_values(
        ["Candidate_Date", "Days_From_Candidate"],
        na_position="last"
    ).reset_index(drop=True)
)


# ========================= CELL 131 =========================
print("Register columns:")
print(events_df.columns.tolist())

print("\nTotal registered events:", len(events_df))
print("Unique register symbols:", events_df["Symbol"].nunique())

display(
    events_df[
        ["Date", "Symbol", "Factor", "Action", "Verification"]
    ].sort_values("Date").reset_index(drop=True)
)


# ========================= CELL 132 =========================
# Build canonical company names from the historical ticker mapping
alias_to_company = {
    str(alias).strip().upper(): str(company).strip().upper()
    for alias, company in ticker_mapping.items()
}

# Register symbols may already use the modern ticker
for company in list(alias_to_company.values()):
    alias_to_company.setdefault(company, company)

events_df["Canonical_Company"] = (
    events_df["Symbol"]
    .astype(str)
    .str.strip()
    .str.upper()
    .map(lambda symbol: alias_to_company.get(symbol, symbol))
)

nearest_matches = []

for _, candidate in inspection_df.iterrows():
    company = str(candidate["Company"]).strip().upper()
    candidate_date = pd.to_datetime(candidate["Date"])

    company_events = events_df[
        events_df["Canonical_Company"] == company
    ].copy()

    if company_events.empty:
        nearest_matches.append({
            "Candidate_Date": candidate_date,
            "Symbol": candidate["Symbol"],
            "Company": company,
            "Candidate_Ratio": candidate["Candidate_Ratio"],
            "Register_Date": pd.NaT,
            "Days_Away": np.nan,
            "Factor": np.nan,
            "Action": "NO REGISTERED EVENTS FOR COMPANY",
            "Verification": ""
        })
        continue

    company_events["Days_Away"] = (
        company_events["Date"] - candidate_date
    ).dt.days

    company_events["Abs_Days_Away"] = (
        company_events["Days_Away"].abs()
    )

    nearest = company_events.sort_values(
        "Abs_Days_Away"
    ).head(3)

    for _, event in nearest.iterrows():
        nearest_matches.append({
            "Candidate_Date": candidate_date,
            "Symbol": candidate["Symbol"],
            "Company": company,
            "Candidate_Ratio": candidate["Candidate_Ratio"],
            "Register_Date": event["Date"],
            "Days_Away": event["Days_Away"],
            "Factor": event["Factor"],
            "Action": event["Action"],
            "Verification": event["Verification"]
        })

nearest_match_df = pd.DataFrame(nearest_matches)

display(
    nearest_match_df.sort_values(
        ["Candidate_Date", "Days_Away"],
        key=lambda col: col.abs() if col.name == "Days_Away" else col,
        na_position="last"
    ).reset_index(drop=True)
)


# ========================= CELL 133 =========================
# Prioritize unexplained source price-scale events for verification

common_ratios = {
    "1/5": 0.20,
    "1/4": 0.25,
    "1/3": 1 / 3,
    "2/5": 0.40,
    "1/2": 0.50,
    "2/3": 2 / 3,
    "3/4": 0.75,
    "5/4": 1.25
}

verification_shortlist = inspection_df.copy()

verification_shortlist["Implied_Price_Multiplier"] = (
    1 / verification_shortlist["Candidate_Ratio"]
)

verification_shortlist["Nearest_Common_Ratio"] = (
    verification_shortlist["Candidate_Ratio"].apply(
        lambda ratio: min(
            common_ratios.values(),
            key=lambda target: abs(ratio - target)
        )
    )
)

verification_shortlist["Ratio_Pattern"] = (
    verification_shortlist["Nearest_Common_Ratio"].map(
        {value: key for key, value in common_ratios.items()}
    )
)

verification_shortlist["Ratio_Difference"] = (
    verification_shortlist["Candidate_Ratio"]
    - verification_shortlist["Nearest_Common_Ratio"]
)

verification_shortlist["Register_Status"] = (
    "No register match within 7 days"
)

display(
    verification_shortlist[
        [
            "Date",
            "Symbol",
            "Return_Pct",
            "Candidate_Ratio",
            "Implied_Price_Multiplier",
            "Ratio_Pattern",
            "Ratio_Difference",
            "Register_Status"
        ]
    ]
    .sort_values("Ratio_Difference", key=lambda col: col.abs())
    .reset_index(drop=True)
)


# ========================= CELL 134 =========================
candidate_dates = pd.to_datetime(
    inspection_df["Date"]
).drop_duplicates()

same_day_extremes = all_extremes[
    pd.to_datetime(all_extremes["Date"]).isin(candidate_dates)
].copy()

same_day_summary = (
    same_day_extremes
    .groupby("Date")
    .agg(
        Extreme_Stock_Count=("Symbol", "count"),
        Median_Return_Pct=("Return_Pct", "median"),
        Positive_Count=("Return_Pct", lambda x: (x > 0).sum()),
        Negative_Count=("Return_Pct", lambda x: (x < 0).sum()),
        Symbols=("Symbol", lambda x: ", ".join(x.astype(str)))
    )
    .reset_index()
    .sort_values("Date")
)

display(same_day_summary)


# ========================= CELL 135 =========================
# Examine the full raw-source cross-section on each candidate date

candidate_dates = pd.to_datetime(
    inspection_df["Date"]
).drop_duplicates()

raw_date_context = source_df[
    source_df["Date"].isin(candidate_dates)
].copy()

raw_date_context["Raw_Return_Pct"] = (
    pd.to_numeric(raw_date_context[close_col], errors="coerce")
    / pd.to_numeric(raw_date_context[prev_close_col], errors="coerce")
    - 1
) * 100

raw_date_context = raw_date_context[
    np.isfinite(raw_date_context["Raw_Return_Pct"])
]

raw_date_summary = (
    raw_date_context
    .groupby("Date")
    .agg(
        Stocks=("Symbol", "count"),
        Median_Raw_Return=("Raw_Return_Pct", "median"),
        Stocks_Above_10Pct=(
            "Raw_Return_Pct",
            lambda x: (x > 10).sum()
        ),
        Stocks_Below_Minus10Pct=(
            "Raw_Return_Pct",
            lambda x: (x < -10).sum()
        ),
        Stocks_Above_15Pct=(
            "Raw_Return_Pct",
            lambda x: (x > 15).sum()
        ),
        Stocks_Below_Minus15Pct=(
            "Raw_Return_Pct",
            lambda x: (x < -15).sum()
        )
    )
    .reset_index()
    .sort_values("Date")
)

display(raw_date_summary)

print("Raw-source stock records with absolute return >= 10%:")
display(
    raw_date_context[
        raw_date_context["Raw_Return_Pct"].abs() >= 10
    ][["Date", "Symbol", "Raw_Return_Pct"]]
    .sort_values(["Date", "Raw_Return_Pct"])
    .reset_index(drop=True)
)


# ========================= CELL 136 =========================
confirmed_actions = pd.DataFrame([
    {"Date": "2009-06-16", "Symbol": "TCS", "Factor": 2, "Action": "1:1 bonus"},
    {"Date": "2010-11-11", "Symbol": "ZEEL", "Factor": 2, "Action": "1:1 bonus"},
    {"Date": "2010-09-08", "Symbol": "BAJAJ-AUTO", "Factor": 2, "Action": "1:1 bonus"},
    {"Date": "2004-06-25", "Symbol": "WIPRO", "Factor": 3, "Action": "2:1 bonus"},
    {"Date": "2005-08-22", "Symbol": "WIPRO", "Factor": 2, "Action": "1:1 bonus"},
    {"Date": "2010-09-08", "Symbol": "BRITANNIA", "Factor": 5, "Action": "Face value split ₹10 to ₹2"}
])

confirmed_actions["Date"] = pd.to_datetime(confirmed_actions["Date"])

action_check = confirmed_actions.merge(
    inspection_df[
        ["Date", "Symbol", "Candidate_Ratio", "Return_Pct",
         "Source_Prev_Close", "Source_Close"]
    ],
    on=["Date", "Symbol"],
    how="left"
)

action_check["Ratio_After_Action"] = (
    action_check["Candidate_Ratio"] * action_check["Factor"]
)

action_check["Implied_Post_Action_Return_Pct"] = (
    action_check["Ratio_After_Action"] - 1
) * 100

display(action_check)


# ========================= CELL 137 =========================
raw_path = PROJECT_ROOT / "data" / "processed" / "nifty50_cleaned.csv"
raw_df = pd.read_csv(raw_path)

# Identify date and symbol columns
date_col = next(c for c in raw_df.columns if c.lower() == "date")
symbol_col = next(c for c in raw_df.columns if c.lower() == "symbol")

raw_df[date_col] = pd.to_datetime(raw_df[date_col], errors="coerce")

britannia_rows = raw_df[
    (raw_df[symbol_col].astype(str).str.upper().str.contains("BRITANNIA", na=False))
    & (raw_df[date_col] >= "2010-09-01")
    & (raw_df[date_col] <= "2010-09-15")
].sort_values(date_col)

display(britannia_rows)


# ========================= CELL 138 =========================
britannia_check = britannia_rows[
    britannia_rows["Date"] == pd.Timestamp("2010-09-08")
].copy()

previous_close = float(britannia_check["Prev Close"].iloc[0])
open_price = float(britannia_check["Open"].iloc[0])
close_price = float(britannia_check["Close"].iloc[0])
split_factor = 5

adjusted_previous_close = previous_close / split_factor

display(pd.DataFrame([{
    "Date": "2010-09-08",
    "Previous_Close": previous_close,
    "Split_Factor": split_factor,
    "Split_Adjusted_Previous_Close": adjusted_previous_close,
    "Open": open_price,
    "Open_Gap_Pct": (open_price / adjusted_previous_close - 1) * 100,
    "Close": close_price,
    "Post_Split_Close_Return_Pct": (
        close_price / adjusted_previous_close - 1
    ) * 100
}]))


# ========================= CELL 139 =========================
register_path = PROJECT_ROOT / "data" / "processed" / "corporate_action_events.csv"

register_df = pd.read_csv(register_path)
display(register_df.columns.to_list())

verified_events = pd.DataFrame([
    {"Date": "2009-06-16", "Symbol": "TCS", "Factor": 2, "Action": "1:1 bonus"},
    {"Date": "2010-11-11", "Symbol": "ZEEL", "Factor": 2, "Action": "1:1 bonus"},
    {"Date": "2010-09-08", "Symbol": "BAJAJ-AUTO", "Factor": 2, "Action": "1:1 bonus"},
    {"Date": "2004-06-25", "Symbol": "WIPRO", "Factor": 3, "Action": "2:1 bonus"},
    {"Date": "2005-08-22", "Symbol": "WIPRO", "Factor": 2, "Action": "1:1 bonus"},
    {"Date": "2010-09-08", "Symbol": "BRITANNIA", "Factor": 5, "Action": "Face value split ₹10 to ₹2"},
])

verified_events["Date"] = pd.to_datetime(verified_events["Date"])
register_df["Date"] = pd.to_datetime(register_df["Date"])

display(verified_events.merge(
    register_df,
    on=["Date", "Symbol", "Factor", "Action"],
    how="left",
    indicator=True
))


# ========================= CELL 140 =========================
verified_events["Date"] = pd.to_datetime(verified_events["Date"])
register_df["Date"] = pd.to_datetime(register_df["Date"])

same_date_symbol = verified_events[
    ["Date", "Symbol"]
].merge(
    register_df,
    on=["Date", "Symbol"],
    how="left",
    suffixes=("_candidate", "_register"),
    indicator=True
)

display(same_date_symbol)
print("Register Factor dtype:", register_df["Factor"].dtype)
print("Candidate Factor dtype:", verified_events["Factor"].dtype)


# ========================= CELL 141 =========================
from datetime import datetime
import shutil

# Reload the register fresh before editing
register_df = pd.read_csv(register_path)
register_df["Date"] = pd.to_datetime(register_df["Date"])
verified_events["Date"] = pd.to_datetime(verified_events["Date"])
register_df["Factor"] = pd.to_numeric(register_df["Factor"], errors="coerce")

# Identify events already present by Date + Symbol
existing_keys = set(zip(
    register_df["Date"].dt.normalize(),
    register_df["Symbol"].astype(str).str.upper()
))

verified_events["key"] = list(zip(
    verified_events["Date"].dt.normalize(),
    verified_events["Symbol"].astype(str).str.upper()
))

events_to_add = verified_events[
    ~verified_events["key"].isin(existing_keys)
].drop(columns="key").copy()

if events_to_add.empty:
    print("No new events to add; register unchanged.")
else:
    # Backup before modifying the register
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = register_path.with_name(
        f"{register_path.stem}_before_verified_events_{timestamp}{register_path.suffix}"
    )
    shutil.copy2(register_path, backup_path)

    # Add verification notes and align columns
    events_to_add["Verification"] = (
        "Corporate action verified; raw price check passed"
    )
    events_to_add["Factor"] = events_to_add["Factor"].astype(float)
    events_to_add = events_to_add[register_df.columns]

    updated_register = pd.concat(
        [register_df, events_to_add],
        ignore_index=True
    )

    updated_register.to_csv(register_path, index=False)

    # Read back and confirm the saved result
    saved_register = pd.read_csv(register_path)
    saved_register["Date"] = pd.to_datetime(saved_register["Date"])

    print("Backup created:", backup_path)
    print("Rows before:", len(register_df))
    print("Rows added:", len(events_to_add))
    print("Rows after:", len(saved_register))
    display(saved_register[
        saved_register["Date"].isin(verified_events["Date"])
        & saved_register["Symbol"].isin(verified_events["Symbol"])
    ].sort_values(["Date", "Symbol"]))
    


# ========================= CELL 142 =========================
script_path = PROJECT_ROOT / "src" / "adjust_prices_for_corporate_actions.py"

script_text = script_path.read_text(encoding="utf-8")

print(script_text[-5000:])


# ========================= CELL 143 =========================
from datetime import datetime
import shutil
import subprocess
import sys

adjusted_path = PROJECT_ROOT / "data" / "processed" / "nifty50_adjusted_prices.csv"
audit_path = PROJECT_ROOT / "data" / "processed" / "corporate_action_adjustment_audit.csv"

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

# Back up current outputs before overwriting
for path in [adjusted_path, audit_path]:
    if path.exists():
        backup_path = path.with_name(
            f"{path.stem}_before_54_events_{timestamp}{path.suffix}"
        )
        shutil.copy2(path, backup_path)
        print("Backup created:", backup_path)

# Run the adjustment script using the active notebook Python environment
result = subprocess.run(
    [sys.executable, str(script_path)],
    cwd=PROJECT_ROOT,
    capture_output=True,
    text=True
)

print(result.stdout)

if result.returncode != 0:
    print("SCRIPT ERROR:")
    print(result.stderr)
    raise RuntimeError("Corporate-action adjustment script failed.")

# Verify output row count against the raw input
raw_check = pd.read_csv(
    PROJECT_ROOT / "data" / "processed" / "nifty50_cleaned.csv"
)
adjusted_check = pd.read_csv(adjusted_path)
audit_check = pd.read_csv(audit_path)

print("Raw rows:", len(raw_check))
print("Adjusted rows:", len(adjusted_check))
print("Audit events:", len(audit_check))

assert len(raw_check) == len(adjusted_check), "Row count changed!"
assert len(audit_check) == 54, "Audit event count is not 54!"

print("Validation passed: row count preserved and all 54 events processed.")


# ========================= CELL 144 =========================
new_event_keys = verified_events[["Date", "Symbol"]].copy()
new_event_keys["Date"] = pd.to_datetime(new_event_keys["Date"])

adjusted_prices = pd.read_csv(adjusted_path)
adjusted_prices["Date"] = pd.to_datetime(adjusted_prices["Date"])

event_validation = new_event_keys.merge(
    adjusted_prices[
        ["Date", "Symbol", "Prev Close", "Open", "Close"]
    ],
    on=["Date", "Symbol"],
    how="left"
)

event_validation["Prev Close"] = pd.to_numeric(
    event_validation["Prev Close"], errors="coerce"
)
event_validation["Open"] = pd.to_numeric(
    event_validation["Open"], errors="coerce"
)
event_validation["Close"] = pd.to_numeric(
    event_validation["Close"], errors="coerce"
)

event_validation["Adjusted_Event_Return_Pct"] = (
    event_validation["Close"] / event_validation["Prev Close"] - 1
) * 100

event_validation["Open_Gap_Pct"] = (
    event_validation["Open"] / event_validation["Prev Close"] - 1
) * 100

display(event_validation)


# ========================= CELL 145 =========================
raw_prices = pd.read_csv(
    PROJECT_ROOT / "data" / "processed" / "nifty50_cleaned.csv"
)

raw_prices["Date"] = pd.to_datetime(raw_prices["Date"])
adjusted_prices["Date"] = pd.to_datetime(adjusted_prices["Date"])

integrity_rows = []

for event in verified_events.itertuples(index=False):
    symbol = event.Symbol
    event_date = event.Date

    raw_event = raw_prices[
        (raw_prices["Symbol"] == symbol)
        & (raw_prices["Date"] == event_date)
    ]

    adjusted_event = adjusted_prices[
        (adjusted_prices["Symbol"] == symbol)
        & (adjusted_prices["Date"] == event_date)
    ]

    previous_adjusted = adjusted_prices[
        (adjusted_prices["Symbol"] == symbol)
        & (adjusted_prices["Date"] < event_date)
    ].sort_values("Date").tail(1)

    integrity_rows.append({
        "Date": event_date,
        "Symbol": symbol,
        "Event_Prev_Close": float(adjusted_event["Prev Close"].iloc[0]),
        "Previous_Adjusted_Close": float(previous_adjusted["Close"].iloc[0]),
        "Prev_Close_Difference": (
            float(adjusted_event["Prev Close"].iloc[0])
            - float(previous_adjusted["Close"].iloc[0])
        ),
        "Raw_Event_Close": float(raw_event["Close"].iloc[0]),
        "Adjusted_Event_Close": float(adjusted_event["Close"].iloc[0]),
        "Event_Close_Unchanged": (
            float(raw_event["Close"].iloc[0])
            == float(adjusted_event["Close"].iloc[0])
        )
    })

integrity_df = pd.DataFrame(integrity_rows)
display(integrity_df)


# ========================= CELL 146 =========================
events_all = pd.read_csv(register_path)
events_all["Date"] = pd.to_datetime(events_all["Date"])
events_all["Factor"] = pd.to_numeric(events_all["Factor"], errors="coerce")

close_scale_check = []

for event in verified_events.itertuples(index=False):
    symbol = event.Symbol
    event_date = pd.Timestamp(event.Date)

    raw_event = raw_prices[
        (raw_prices["Symbol"] == symbol)
        & (raw_prices["Date"] == event_date)
    ]

    final_event = adjusted_prices[
        (adjusted_prices["Symbol"] == symbol)
        & (adjusted_prices["Date"] == event_date)
    ]

    # Find later events belonging to the same company,
    # including historical ticker aliases handled by the adjustment script.
    later_factors = []

    for registered_event in events_all.itertuples(index=False):
        registered_symbol = registered_event.Symbol
        company_symbols = (
            [registered_symbol]
            + COMPANY_ALIASES.get(registered_symbol, [])
        )

        if symbol in company_symbols and registered_event.Date > event_date:
            later_factors.append(float(registered_event.Factor))

    cumulative_later_factor = float(np.prod(later_factors)) if later_factors else 1.0

    raw_close = float(raw_event["Close"].iloc[0])
    adjusted_close = float(final_event["Close"].iloc[0])
    expected_final_close = raw_close / cumulative_later_factor

    close_scale_check.append({
        "Date": event_date,
        "Symbol": symbol,
        "Raw_Event_Close": raw_close,
        "Cumulative_Later_Factor": cumulative_later_factor,
        "Expected_Final_Adjusted_Close": expected_final_close,
        "Actual_Final_Adjusted_Close": adjusted_close,
        "Difference": adjusted_close - expected_final_close,
        "Close_Scale_Matches": np.isclose(
            adjusted_close, expected_final_close, rtol=1e-9, atol=1e-6
        )
    })

close_scale_df = pd.DataFrame(close_scale_check)
display(close_scale_df)


# ========================= CELL 147 =========================
# Alias mapping used by the corporate-action adjustment script
company_aliases = {
    "HINDUNILVR": ["HINDLEVER"],
    "HEROMOTOCO": ["HEROHONDA"],
    "HINDALCO": ["HINDALC0"],
    "INFY": ["INFOSYSTCH"],
    "AXISBANK": ["UTIBANK"],
    "TATASTEEL": ["TISCO"],
    "BAJFINANCE": ["BAJAUTOFIN"],
}

events_all = pd.read_csv(register_path)
events_all["Date"] = pd.to_datetime(events_all["Date"])
events_all["Factor"] = pd.to_numeric(events_all["Factor"], errors="coerce")

close_scale_check = []

for event in verified_events.itertuples(index=False):
    symbol = event.Symbol
    event_date = pd.Timestamp(event.Date)

    raw_event = raw_prices[
        (raw_prices["Symbol"] == symbol)
        & (raw_prices["Date"] == event_date)
    ]

    final_event = adjusted_prices[
        (adjusted_prices["Symbol"] == symbol)
        & (adjusted_prices["Date"] == event_date)
    ]

    later_factors = []

    for registered_event in events_all.itertuples(index=False):
        registered_symbol = registered_event.Symbol
        company_symbols = (
            [registered_symbol]
            + company_aliases.get(registered_symbol, [])
        )

        if symbol in company_symbols and registered_event.Date > event_date:
            later_factors.append(float(registered_event.Factor))

    cumulative_later_factor = (
        float(np.prod(later_factors)) if later_factors else 1.0
    )

    raw_close = float(raw_event["Close"].iloc[0])
    adjusted_close = float(final_event["Close"].iloc[0])
    expected_final_close = raw_close / cumulative_later_factor

    close_scale_check.append({
        "Date": event_date,
        "Symbol": symbol,
        "Raw_Event_Close": raw_close,
        "Cumulative_Later_Factor": cumulative_later_factor,
        "Expected_Final_Adjusted_Close": expected_final_close,
        "Actual_Final_Adjusted_Close": adjusted_close,
        "Difference": adjusted_close - expected_final_close,
        "Close_Scale_Matches": np.isclose(
            adjusted_close, expected_final_close, rtol=1e-9, atol=1e-6
        )
    })

close_scale_df = pd.DataFrame(close_scale_check)
display(close_scale_df)


# ========================= CELL 148 =========================

