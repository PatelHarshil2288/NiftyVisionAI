
from pathlib import Path
import json
import time
import requests
import numpy as np
import pandas as pd

# ============================================================
# NIFTYVISIONAI — TASK 2 FINAL VALIDATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PROCESSED = DATA / "processed"
RAW = DATA / "raw"
OUTPUT = PROCESSED / "task2_final"
OUTPUT.mkdir(parents=True, exist_ok=True)

PRICE_FILE = PROCESSED / "nifty50_adjusted_prices.csv"

START_YEAR = 2014
END_DATE = pd.Timestamp("2021-04-30")
LOOKBACK_YEARS = 3
MIN_OBSERVATIONS = 500
PORTFOLIO_SIZE = 10
COST_BPS = [0, 10, 25, 50]
TRADING_DAYS = 252

ALIASES = {
    "HEROHONDA": "HEROMOTOCO",
    "INFOSYSTCH": "INFY",
}

# ------------------------------------------------------------
# 1. Load and validate adjusted stock data
# ------------------------------------------------------------

if not PRICE_FILE.exists():
    raise FileNotFoundError(f"Missing input: {PRICE_FILE}")

df = pd.read_csv(PRICE_FILE, low_memory=False)
required = {"Date", "Symbol", "Close"}

if not required.issubset(df.columns):
    raise ValueError(f"Missing columns: {required - set(df.columns)}")

df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
df = df.dropna(subset=["Date", "Symbol", "Close"])
df = df[df["Close"] > 0].copy()

df["Company"] = df["Symbol"].replace(ALIASES)
df = df.sort_values(["Company", "Date"])
df = df.drop_duplicates(["Company", "Date"], keep="last")

df["Previous_Date"] = df.groupby("Company")["Date"].shift(1)
df["Gap_Days"] = (
    df["Date"] - df["Previous_Date"]
).dt.days

df["Return"] = df.groupby("Company")["Close"].pct_change()
df.loc[df["Gap_Days"] > 7, "Return"] = np.nan

df = df[
    (df["Date"] <= END_DATE)
].copy()

print("Input rows:", len(df))
print("Companies:", df["Company"].nunique())
print("Date range:", df["Date"].min(), "to", df["Date"].max())

# ------------------------------------------------------------
# 2. Fetch official NSE Indices benchmark data
#    Endpoint is undocumented and may change.
# ------------------------------------------------------------


def fetch_nse_endpoint(endpoint, start, end):
    import json
    import requests

    url = f"https://www.niftyindices.com/BackPage/{endpoint}"
    
    cinfo = (
        "{'name':'NIFTY 50',"
        f"'startDate':'{start.strftime('%d %b %Y')}',"
        f"'endDate':'{end.strftime('%d %b %Y')}',"
        "'indexName':'NIFTY 50'}"
    )

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36"
        ),
        "Accept": "application/json, text/javascript, */*",
        "Content-Type": "application/json; charset=UTF-8",
        "Referer": "https://www.niftyindices.com/reports/historical-data",
        "Origin": "https://www.niftyindices.com",
        "X-Requested-With": "XMLHttpRequest",
    }

    response = requests.post(
        url,
        json={"cinfo": cinfo},
        headers=headers,
        timeout=45
    )
    print("Final response URL:", response.url)
    print("Redirect history:", [
        (r.status_code, r.url) for r in response.history
    ])

    print("NSE URL:", url)
    print("NSE HTTP status:", response.status_code)
    print("NSE content type:", response.headers.get("Content-Type"))
    print("NSE response preview:", repr(response.text[:500]))

    response.raise_for_status()

    
    try:
        result = response.json()
    except requests.exceptions.JSONDecodeError as exc:
        raise RuntimeError(
            "NSE did not return JSON. See HTTP status and response preview above."
        ) from exc

    # NSE returns a JSON list directly, not always an object with "d".
    if isinstance(result, list):
        data = result
    elif isinstance(result, dict):
        data = result.get("d", [])
    else:
        raise RuntimeError(
            f"Unexpected NSE response type: {type(result).__name__}"
        )

    if isinstance(data, str):
        try:
            data = json.loads(data)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                "NSE returned an invalid JSON data field: " + data[:400]
            ) from exc

    if not isinstance(data, list) or not data:
        raise RuntimeError("NSE returned no usable historical records.")

    print("NSE records received:", len(data))
    print("NSE columns:", list(data[0].keys()))

    return pd.DataFrame(data)



def fetch_benchmark(endpoint, value_column):
    pieces = []
    start = pd.Timestamp("2014-01-01")

    while start <= END_DATE:
        end = min(
            start + pd.DateOffset(months=11, days=30),
            END_DATE
        )

        frame = fetch_nse_endpoint(endpoint, start, end)

        if frame.empty:
            raise RuntimeError(
                f"No benchmark data received for {start.date()} to {end.date()}"
            )

        pieces.append(frame)

        print(
            "Downloaded:",
            start.date(),
            "to",
            end.date()
        )

        time.sleep(1.5)
        start = end + pd.Timedelta(days=1)

    result = pd.concat(pieces, ignore_index=True)

    # Normalize column names to handle NSE naming variations.
    def normalize_column(column):
        return "".join(
            char.lower()
            for char in str(column)
            if char.isalnum()
        )

    column_lookup = {
        normalize_column(column): column
        for column in result.columns
    }

    # Support both PR and TRI date-column names.
    date_col = (
        column_lookup.get("historicaldate")
        or column_lookup.get("date")
    )

    # Match value columns irrespective of spaces or capitalization.
    value_col = column_lookup.get(
        normalize_column(value_column)
    )

    if date_col is None or value_col is None:
        raise RuntimeError(
            f"Unexpected NSE response columns: "
            f"{result.columns.tolist()}. "
            f"Expected date and {value_column}."
        )

    # Parse dates and numeric benchmark values.
    result["Date"] = pd.to_datetime(
        result[date_col],
        errors="coerce",
        dayfirst=True
    )

    result[value_column] = pd.to_numeric(
        result[value_col].astype(str).str.replace(",", "", regex=False),
        errors="coerce"
    )

    cleaned = (
        result[["Date", value_column]]
        .dropna()
        .drop_duplicates("Date")
        .sort_values("Date")
        .reset_index(drop=True)
    )

    if cleaned.empty:
        raise RuntimeError(
            f"No valid benchmark observations for {endpoint}"
        )

    print(f"Validated {endpoint}:")
    print("Records:", len(cleaned))
    print("Date range:", cleaned["Date"].min(), "to", cleaned["Date"].max())
    print("Missing values:", cleaned.isna().sum().to_dict())

    return cleaned


print("\nDownloading NIFTY 50 PR...")
pr = fetch_benchmark(
    "getHistoricaldatatabletoString", "CLOSE"
).rename(columns={"CLOSE": "NIFTY50_PR"})

print("\nDownloading NIFTY 50 TRI...")
tri = fetch_benchmark(
    "getTotalReturnIndexString", "Total Returns Index"
)

benchmark = pr.merge(tri, on="Date", how="inner")
benchmark = benchmark.sort_values("Date").drop_duplicates("Date")

if benchmark.empty:
    raise RuntimeError("No overlapping PR/TRI benchmark dates.")

benchmark["PR_Return"] = benchmark["NIFTY50_PR"].pct_change()
benchmark["TRI_Return"] = benchmark["Total Returns Index"].pct_change()

benchmark.to_csv(OUTPUT / "nifty50_benchmark_data.csv", index=False)

# ------------------------------------------------------------
# 3. Annual point-in-time stock selection
# ------------------------------------------------------------

calendar = pd.DatetimeIndex(sorted(df["Date"].unique()))
annual_selections = []
annual_daily = []
annual_diagnostics = []

for year in range(START_YEAR, END_DATE.year + 1):
    formation = pd.Timestamp(f"{year - 1}-12-31")
    lookback_start = formation - pd.DateOffset(years=LOOKBACK_YEARS)

    history = df[
        (df["Date"] > lookback_start) &
        (df["Date"] <= formation)
    ].copy()

    metrics = []

    for symbol, stock in history.groupby("Company"):
        returns = stock["Return"].dropna()

        if len(returns) < MIN_OBSERVATIONS:
            continue

        if (formation - stock["Date"].max()).days > 10:
            continue

        volatility = returns.std(ddof=1)
        if not np.isfinite(volatility) or volatility <= 0:
            continue

        sharpe = (
            returns.mean() / volatility * np.sqrt(TRADING_DAYS)
        )

        metrics.append({
            "Company": symbol,
            "Valid_Returns": len(returns),
            "Lookback_Sharpe_Zero_RF": sharpe,
            "Lookback_Volatility": volatility * np.sqrt(TRADING_DAYS),
        })

    ranking = pd.DataFrame(metrics)

    if len(ranking) < PORTFOLIO_SIZE:
        print(f"WARNING: only {len(ranking)} eligible stocks for {year}")
        continue

    selected = (
        ranking.sort_values(
            "Lookback_Sharpe_Zero_RF", ascending=False
        )
        .head(PORTFOLIO_SIZE)
        .reset_index(drop=True)
    )

    selected["Formation_Year"] = year
    selected["Rank"] = np.arange(1, len(selected) + 1)
    selected["Initial_Weight"] = 1 / len(selected)

    annual_selections.append(selected)

    holdings = selected["Company"].tolist()
    year_dates = calendar[calendar.year == year]
    year_dates = year_dates[year_dates <= END_DATE]

    if len(year_dates) == 0:
        continue

    start_date = year_dates[0]
    end_date = year_dates[-1]

    year_prices = df[
        df["Company"].isin(holdings) &
        (df["Date"] >= start_date) &
        (df["Date"] <= end_date)
    ].copy()

    returns_matrix = pd.DataFrame(
        index=year_dates, columns=holdings, dtype=float
    )

    for symbol in holdings:
        stock = (
            year_prices[year_prices["Company"] == symbol]
            .sort_values("Date")
            .set_index("Date")
        )

        stock_returns = stock["Close"].pct_change()
        stock_returns.loc[stock["Gap_Days"] > 7] = np.nan

        returns_matrix.loc[
            returns_matrix.index.intersection(stock_returns.index),
            symbol
        ] = stock_returns.reindex(
            returns_matrix.index.intersection(stock_returns.index)
        ).values

    weights = pd.Series(1 / len(holdings), index=holdings)
    previous_weights = weights.copy()

    for date in year_dates:
        stock_returns = returns_matrix.loc[date]

        # Missing observations earn zero for this session.
        # Their capital remains invested at its previous value.
        usable = stock_returns.notna()
        daily_return = float(
            (weights[usable] * stock_returns[usable]).sum()
        )

        turnover = float(
            (weights - previous_weights).abs().sum() / 2
        ) if date == year_dates[0] else 0.0

        annual_daily.append({
            "Date": date,
            "Year": year,
            "Gross_Return": daily_return,
            "Turnover": turnover,
            "Missing_Holdings": int((~usable).sum()),
        })

        # Weights drift only when a valid return is observed.
        growth = weights.copy()
        growth.loc[usable] *= (1 + stock_returns.loc[usable])
        total = growth.sum()

        if total > 0:
            weights = growth / total

        previous_weights = weights.copy()

    annual_diagnostics.append({
        "Year": year,
        "Selected_Stocks": len(holdings),
        "First_Holding_Date": start_date,
        "Last_Holding_Date": end_date,
        "Average_Missing_Holdings": returns_matrix.isna().sum(axis=1).mean(),
        "Days_With_All_Holdings": int(returns_matrix.notna().all(axis=1).sum()),
    })

# ------------------------------------------------------------
# 4. Build portfolio return series and cost scenarios
# ------------------------------------------------------------

if not annual_daily:
    raise RuntimeError("No annual portfolio returns were generated.")

daily = pd.DataFrame(annual_daily).sort_values("Date")
daily = daily.drop_duplicates("Date", keep="last")

for bps in COST_BPS:
    cost_rate = bps / 10000
    daily[f"Net_Return_{bps}bps"] = (
        daily["Gross_Return"] - daily["Turnover"] * cost_rate
    )

# ------------------------------------------------------------
# 5. Align benchmark and portfolio dates
# ------------------------------------------------------------

comparison = daily.merge(
    benchmark[["Date", "PR_Return", "TRI_Return"]],
    on="Date",
    how="inner"
).dropna(subset=["PR_Return", "TRI_Return"])

if len(comparison) < 100:
    raise RuntimeError(
        f"Too few matched benchmark dates: {len(comparison)}"
    )

# ------------------------------------------------------------
# 6. Calculate metrics using the same date range
# ------------------------------------------------------------

def performance_metrics(returns, dates):
    r = pd.Series(returns).reset_index(drop=True)
    d = pd.Series(pd.to_datetime(dates)).reset_index(drop=True)

    valid = r.notna() & np.isfinite(r)
    r = r[valid]
    d = d[valid]

    equity = (1 + r).cumprod()
    total_return = equity.iloc[-1] - 1

    elapsed_years = (
        (d.iloc[-1] - d.iloc[0]).days / 365.25
    )

    cagr = (
        equity.iloc[-1] ** (1 / elapsed_years) - 1
        if elapsed_years > 0 else np.nan
    )

    vol = r.std(ddof=1) * np.sqrt(TRADING_DAYS)
    sharpe = (
        r.mean() / r.std(ddof=1) * np.sqrt(TRADING_DAYS)
        if r.std(ddof=1) > 0 else np.nan
    )

    drawdown = equity / equity.cummax() - 1

    return {
        "Observations": len(r),
        "Start_Date": d.iloc[0],
        "End_Date": d.iloc[-1],
        "Total_Return": total_return,
        "CAGR": cagr,
        "Annualized_Volatility": vol,
        "Sharpe_Zero_RF": sharpe,
        "Max_Drawdown": drawdown.min(),
    }


results = []

for label, column in [
    ("Portfolio_Gross", "Gross_Return"),
    ("Portfolio_Net_10bps", "Net_Return_10bps"),
    ("Portfolio_Net_25bps", "Net_Return_25bps"),
    ("Portfolio_Net_50bps", "Net_Return_50bps"),
    ("NIFTY50_PR", "PR_Return"),
    ("NIFTY50_TRI", "TRI_Return"),
]:
    metrics = performance_metrics(
        comparison[column], comparison["Date"]
    )
    metrics["Series"] = label
    results.append(metrics)

summary = pd.DataFrame(results)

# ------------------------------------------------------------
# 7. Save all deliverables
# ------------------------------------------------------------

pd.concat(annual_selections, ignore_index=True).to_csv(
    OUTPUT / "annual_stock_selections.csv", index=False
)

daily.to_csv(
    OUTPUT / "portfolio_daily_returns.csv", index=False
)

comparison.to_csv(
    OUTPUT / "portfolio_benchmark_comparison_daily.csv", index=False
)

summary.to_csv(
    OUTPUT / "portfolio_final_performance_metrics.csv", index=False
)

pd.DataFrame(annual_diagnostics).to_csv(
    OUTPUT / "portfolio_data_coverage_diagnostics.csv", index=False
)

# Annual portfolio performance
annual_results = []

for year, group in daily.groupby("Year"):
    metrics = performance_metrics(
        group["Gross_Return"], group["Date"]
    )
    metrics["Year"] = year
    annual_results.append(metrics)

pd.DataFrame(annual_results).to_csv(
    OUTPUT / "portfolio_annual_performance.csv", index=False
)

print("\n================ TASK 2 RESULTS ================")
print(summary.round(4).to_string(index=False))

print("\nAnnual holdings:")
for selection in annual_selections:
    year = int(selection["Formation_Year"].iloc[0])
    print(year, ":", ", ".join(selection["Company"].tolist()))

print("\nOutput directory:", OUTPUT)
print("Files:")
for file in sorted(OUTPUT.glob("*.csv")):
    print(" -", file.name)

print("\nIMPORTANT LIMITATIONS:")
print("1. The 65-symbol historical dataset is not a point-in-time NIFTY 50 universe.")
print("2. Stock returns are split/bonus adjusted, not dividend adjusted.")
print("3. Missing stock observations are treated as zero return for that session.")
print("4. Transaction costs are simplified turnover-based sensitivities.")
print("5. Sharpe uses a zero risk-free rate.")
print("6. NSE historical-data endpoints are undocumented and may change.")
