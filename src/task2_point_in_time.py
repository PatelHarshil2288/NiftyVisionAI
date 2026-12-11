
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
OUTPUT = PROCESSED / "task2_point_in_time"
OUTPUT.mkdir(parents=True, exist_ok=True)

PRICE_FILE = PROCESSED / "nifty50_adjusted_prices.csv"
MEMBERSHIP_FILE = DATA / "reference" / "nse_index_membership_history_corrected.csv"

START_YEAR = 2014
END_DATE = pd.Timestamp("2021-04-30")
LOOKBACK_YEARS = 3
MIN_OBSERVATIONS = 500
PORTFOLIO_SIZE = 10
COST_BPS = [0, 10, 25, 50]
TRADING_DAYS = 252

ALIASES = {'HEROHONDA': 'HEROMOTOCO', 'INFOSYSTCH': 'INFY', 'ZEETELE': 'ZEEL', 'HINDLEVER': 'HINDUNILVR', 'KOTAKMAH': 'KOTAKBANK', 'TELCO': 'TATAMOTORS', 'UTIBANK': 'AXISBANK', 'BAJAUTOFIN': 'BAJFINANCE', 'BHARTI': 'BHARTIARTL', 'HINDALC0': 'HINDALCO', 'TISCO': 'TATASTEEL', 'JSWSTL': 'JSWSTEEL', 'UNIPHOS': 'UPL', 'MUNDRAPORT': 'ADANIPORTS', 'SESAGOA': 'VEDL', 'SSLT': 'VEDL'}

MAPPING_TRANSITIONS = [('HEROHONDA', 'HEROMOTOCO'), ('INFOSYSTCH', 'INFY'), ('ZEETELE', 'ZEEL'), ('HINDLEVER', 'HINDUNILVR'), ('KOTAKMAH', 'KOTAKBANK'), ('TELCO', 'TATAMOTORS'), ('UTIBANK', 'AXISBANK'), ('BAJAUTOFIN', 'BAJFINANCE'), ('BHARTI', 'BHARTIARTL'), ('HINDALC0', 'HINDALCO'), ('TISCO', 'TATASTEEL'), ('JSWSTL', 'JSWSTEEL'), ('UNIPHOS', 'UPL'), ('MUNDRAPORT', 'ADANIPORTS'), ('SESAGOA', 'SSLT'), ('SSLT', 'VEDL')]
# Candidate historical ticker transitions inferred from the supplied dataset. Confirm against official corporate-history records before publication.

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

raw_symbol_count = df["Symbol"].nunique()

# Create a transparent audit of each proposed historical ticker transition.
mapping_rows = []
for old_symbol, new_symbol in MAPPING_TRANSITIONS:
    old_rows = df[df["Symbol"] == old_symbol].sort_values("Date")
    new_rows = df[df["Symbol"] == new_symbol].sort_values("Date")

    if old_rows.empty or new_rows.empty:
        mapping_rows.append({
            "Old_Symbol": old_symbol,
            "Next_Symbol": new_symbol,
            "Status": "MISSING_SYMBOL",
        })
        continue

    old_last = old_rows.iloc[-1]
    new_first = new_rows.iloc[0]
    gap_days = (new_first["Date"] - old_last["Date"]).days

    mapping_rows.append({
        "Old_Symbol": old_symbol,
        "Next_Symbol": new_symbol,
        "Old_First_Date": old_rows["Date"].min(),
        "Old_Last_Date": old_last["Date"],
        "New_First_Date": new_first["Date"],
        "New_Last_Date": new_rows["Date"].max(),
        "Gap_Calendar_Days": gap_days,
        "Old_Last_Close": old_last["Close"],
        "New_First_Close": new_first["Close"],
        "Boundary_Close_Ratio": (
            new_first["Close"] / old_last["Close"]
            if old_last["Close"] else np.nan
        ),
        "Old_Records": len(old_rows),
        "New_Records": len(new_rows),
        "Status": (
            "ADJACENT_NON_OVERLAPPING"
            if gap_days > 0 and gap_days <= 7
            else "REVIEW_REQUIRED"
        ),
    })

mapping_audit = pd.DataFrame(mapping_rows)
mapping_audit.to_csv(
    OUTPUT / "historical_ticker_mapping_audit.csv", index=False
)

df["Company"] = df["Symbol"].replace(ALIASES)
print("Raw ticker symbols:", raw_symbol_count)
print("Consolidated company identities:", df["Company"].nunique())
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


# Reuse the previously downloaded, verified benchmark file whenever possible.
# This prevents a temporary NSE timeout from forcing a complete redownload.
BENCHMARK_CACHE = PROCESSED / "task2_final" / "nifty50_benchmark_data.csv"
REQUIRED_BENCHMARK_COLUMNS = {
    "Date", "NIFTY50_PR", "Total Returns Index"
}

def load_cached_benchmark(cache_file):
    if not cache_file.exists():
        print("Benchmark cache not found:", cache_file)
        return None

    print("\\nChecking existing benchmark cache:", cache_file)
    cached = pd.read_csv(cache_file)

    missing_columns = REQUIRED_BENCHMARK_COLUMNS - set(cached.columns)
    if missing_columns:
        raise RuntimeError(
            f"Benchmark cache is missing required columns: {sorted(missing_columns)}"
        )

    cached["Date"] = pd.to_datetime(cached["Date"], errors="coerce")
    for column in ["NIFTY50_PR", "Total Returns Index"]:
        cached[column] = pd.to_numeric(cached[column], errors="coerce")

    cached = (
        cached.dropna(subset=["Date", "NIFTY50_PR", "Total Returns Index"])
        .sort_values("Date")
        .drop_duplicates("Date", keep="last")
        .reset_index(drop=True)
    )

    cached = cached[
        (cached["Date"] >= pd.Timestamp("2014-01-01")) &
        (cached["Date"] <= END_DATE)
    ].copy()

    if cached.empty:
        raise RuntimeError("Benchmark cache contains no usable observations.")

    cache_start = cached["Date"].min()
    cache_end = cached["Date"].max()

    print("Cached observations:", len(cached))
    print("Cached date range:", cache_start.date(), "to", cache_end.date())

    if cache_start > pd.Timestamp("2014-01-01") or cache_end < END_DATE:
        raise RuntimeError(
            "Benchmark cache does not cover the complete required period "
            "2014-01-01 to 2021-04-30. Refusing to run with partial benchmark data."
        )

    if (cached[["NIFTY50_PR", "Total Returns Index"]] <= 0).any().any():
        raise RuntimeError("Benchmark cache contains non-positive index levels.")

    # Recalculate returns from index levels rather than trusting cached return columns.
    cached["PR_Return"] = cached["NIFTY50_PR"].pct_change()
    cached["TRI_Return"] = cached["Total Returns Index"].pct_change()

    if cached["PR_Return"].notna().sum() < 1000 or cached["TRI_Return"].notna().sum() < 1000:
        raise RuntimeError("Benchmark cache has too few valid daily returns.")

    print("Benchmark cache validation: PASSED")
    return cached[
        ["Date", "NIFTY50_PR", "Total Returns Index", "PR_Return", "TRI_Return"]
    ].copy()


benchmark = load_cached_benchmark(BENCHMARK_CACHE)

if benchmark is None:
    print("\\nNo existing cache. Downloading NIFTY 50 PR from NSE...")
    pr = fetch_benchmark(
        "getHistoricaldatatabletoString", "CLOSE"
    ).rename(columns={"CLOSE": "NIFTY50_PR"})

    print("\\nDownloading NIFTY 50 TRI from NSE...")
    tri = fetch_benchmark(
        "getTotalReturnIndexString", "Total Returns Index"
    )

    benchmark = pr.merge(tri, on="Date", how="inner")
    benchmark = benchmark.sort_values("Date").drop_duplicates("Date")

    if benchmark.empty:
        raise RuntimeError("No overlapping PR/TRI benchmark dates.")

    benchmark["PR_Return"] = benchmark["NIFTY50_PR"].pct_change()
    benchmark["TRI_Return"] = benchmark["Total Returns Index"].pct_change()

else:
    print("Using validated local benchmark cache; no NSE request required.")

benchmark.to_csv(OUTPUT / "nifty50_benchmark_data.csv", index=False)

# ------------------------------------------------------------
# 3. Annual point-in-time stock selection
# ------------------------------------------------------------

calendar = pd.DatetimeIndex(sorted(df["Date"].unique()))

# Use only dates with valid PR and TRI daily returns so portfolio and
# benchmark start/end on exactly the same comparison sessions.
benchmark_return_dates = pd.DatetimeIndex(
    benchmark.loc[
        benchmark["PR_Return"].notna() & benchmark["TRI_Return"].notna(),
        "Date"
    ].sort_values()
)
calendar = calendar.intersection(benchmark_return_dates)

if len(calendar) == 0:
    raise RuntimeError("No overlapping stock and benchmark return dates.")

# Load reconstructed historical NIFTY 50 membership.
if not MEMBERSHIP_FILE.exists():
    raise FileNotFoundError(f"Missing membership reference: {MEMBERSHIP_FILE}")

membership = pd.read_csv(MEMBERSHIP_FILE)

required_membership_columns = {
    "index_id", "symbol", "valid_from", "valid_to"
}
if not required_membership_columns.issubset(membership.columns):
    raise ValueError(
        "Membership file missing columns: "
        f"{required_membership_columns - set(membership.columns)}"
    )

membership = membership[
    membership["index_id"].astype(str).str.strip() == "217"
].copy()

membership["symbol"] = membership["symbol"].astype(str).str.strip()
membership["valid_from"] = pd.to_datetime(
    membership["valid_from"], errors="coerce"
)
membership["valid_to"] = pd.to_datetime(
    membership["valid_to"], errors="coerce"
)

if membership["valid_from"].isna().any():
    raise ValueError("Membership file contains invalid valid_from dates.")

membership["Company"] = membership["symbol"].replace(ALIASES)

if membership["Company"].isna().any():
    raise ValueError("Membership file contains missing company identities.")

print("NIFTY 50 membership records:", len(membership))
print("Membership reference:", MEMBERSHIP_FILE)

annual_selections = []
annual_daily = []
annual_diagnostics = []
prior_year_weights = pd.Series(dtype=float)

for year in range(START_YEAR, END_DATE.year + 1):
    formation = pd.Timestamp(f"{year - 1}-12-31")
    lookback_start = formation - pd.DateOffset(years=LOOKBACK_YEARS)

    year_dates = calendar[calendar.year == year]
    year_dates = year_dates[year_dates <= END_DATE]

    if len(year_dates) == 0:
        print(f"WARNING: no portfolio dates available for {year}")
        continue

    start_date = year_dates[0]
    end_date = year_dates[-1]

    # Membership is evaluated on the actual first portfolio session.
    # valid_to is treated as the first date on which membership is inactive.
    active_members = membership[
        (membership["valid_from"] <= start_date) &
        (
            membership["valid_to"].isna() |
            (membership["valid_to"] > start_date)
        )
    ].copy()

    active_companies = set(active_members["Company"].unique())

    if len(active_companies) != 50:
        raise RuntimeError(
            f"Expected 50 active NIFTY 50 companies for {year} "
            f"on {start_date.date()}, found {len(active_companies)}. "
            "Review the membership reference before running the backtest."
        )

    history = df[
        (df["Date"] > lookback_start) &
        (df["Date"] <= formation) &
        (df["Company"].isin(active_companies))
    ].copy()

    print(
        f"{year}: portfolio start={start_date.date()}, "
        f"active NIFTY 50 constituents={len(active_companies)}, "
        f"companies with lookback data={history['Company'].nunique()}"
    )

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

        # IMPORTANT: df["Return"] was calculated on the complete
        # historical series before this year-only filter. Therefore,
        # the first trading day of each year retains its prior-close return.
        stock_returns = stock["Return"]

        returns_matrix.loc[
            returns_matrix.index.intersection(stock_returns.index),
            symbol
        ] = stock_returns.reindex(
            returns_matrix.index.intersection(stock_returns.index)
        ).values

    target_weights = pd.Series(
        1 / len(holdings), index=holdings, dtype=float
    )

    # Rebalance at the first trading day's CLOSE:
    # - From year 2 onward, the PREVIOUS portfolio earns the first session's
    #   close-to-close return.
    # - The new portfolio is purchased at that session's close and starts
    #   earning returns on the following session.
    # - At the initial 2014 inception, capital is held in cash for the first
    #   measured session and the first portfolio is purchased at that close.
    weights = target_weights.copy()

    for date_position, date in enumerate(year_dates):
        if date_position == 0:
            if prior_year_weights.empty:
                # Initial inception: remain in cash during the first session.
                daily_return = 0.0
                turnover = 1.0
                missing_count = 0
            else:
                # Existing holdings earn this session's return before the
                # rebalance is executed at the close.
                old_weights = prior_year_weights.copy()
                old_returns = (
                    df.loc[
                        (df["Date"] == date) &
                        (df["Company"].isin(old_weights.index)),
                        ["Company", "Return"]
                    ]
                    .drop_duplicates("Company", keep="last")
                    .set_index("Company")["Return"]
                    .reindex(old_weights.index)
                )

                usable_old = old_returns.notna()
                daily_return = float(
                    (old_weights[usable_old] * old_returns[usable_old]).sum()
                )
                missing_count = int((~usable_old).sum())

                old_growth = old_weights.copy()
                old_growth.loc[usable_old] *= (
                    1 + old_returns.loc[usable_old]
                )
                old_total = old_growth.sum()
                drifted_old_weights = (
                    old_growth / old_total
                    if old_total > 0 else old_weights
                )

                union = drifted_old_weights.index.union(target_weights.index)
                turnover = float(
                    (
                        target_weights.reindex(union, fill_value=0)
                        - drifted_old_weights.reindex(union, fill_value=0)
                    ).abs().sum() / 2
                )

            # Rebalance takes place at this session's close. The new
            # target portfolio earns returns beginning on the next session.
            weights = target_weights.copy()

        else:
            stock_returns = returns_matrix.loc[date]
            usable = stock_returns.notna()
            daily_return = float(
                (weights[usable] * stock_returns[usable]).sum()
            )
            turnover = 0.0
            missing_count = int((~usable).sum())

            # Drift the holdings after the session's return.
            growth = weights.copy()
            growth.loc[usable] *= (1 + stock_returns.loc[usable])
            total = growth.sum()
            if total > 0:
                weights = growth / total

        annual_daily.append({
            "Date": date,
            "Year": year,
            "Gross_Return": daily_return,
            "Turnover": turnover,
            "Missing_Holdings": missing_count,
        })

    # Carry the actual drifted end-of-year weights into next year's rebalance.
    prior_year_weights = weights.copy()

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
    # Apply trading costs multiplicatively to NAV at the rebalance.
    daily[f"Net_Return_{bps}bps"] = (
        (1 + daily["Gross_Return"]) *
        (1 - daily["Turnover"] * cost_rate) - 1
    )

# ------------------------------------------------------------
# 5. Align benchmark and portfolio dates
# ------------------------------------------------------------


comparison = daily.merge(
    benchmark[["Date", "PR_Return", "TRI_Return"]],
    on="Date",
    how="inner"
).dropna(subset=["PR_Return", "TRI_Return"]).copy()

if len(comparison) < 100:
    raise RuntimeError(
        f"Too few matched benchmark dates: {len(comparison)}"
    )

# The strategy invests at the close of its first session.
# Therefore, benchmark returns must also begin from that closing level.
first_date = comparison["Date"].min()

comparison.loc[
    comparison["Date"] == first_date,
    ["PR_Return", "TRI_Return"]
] = 0.0

# Validate identical starting date and zero initial returns.
assert comparison["Date"].iloc[0] == daily["Date"].min()
assert comparison["PR_Return"].iloc[0] == 0.0
assert comparison["TRI_Return"].iloc[0] == 0.0


# ------------------------------------------------------------
# 6. Calculate metrics using the same date range
# ------------------------------------------------------------

def performance_metrics(returns, dates):
    r = pd.Series(returns).reset_index(drop=True)
    d = pd.Series(pd.to_datetime(dates)).reset_index(drop=True)

    valid = r.notna() & np.isfinite(r)
    r = r[valid]
    d = d[valid]

    # Include starting capital (1.0) so drawdowns from the initial
    # investment are measured correctly.
    equity = pd.concat(
        [
            pd.Series([1.0]),
            (1 + r).cumprod().reset_index(drop=True)
        ],
        ignore_index=True
    )
    total_return = equity.iloc[-1] - 1

    elapsed_years = (
        (d.iloc[-1] - d.iloc[0]).days / 365.25
    )

    cagr = (
        equity.iloc[-1] ** (1 / elapsed_years) - 1
        if elapsed_years > 0 else np.nan
    )

    
# Exclude the initial zero-return starting point from daily statistics.
# It represents the investment starting capital, not a return interval.
    period_returns = r.iloc[1:]

    daily_std = period_returns.std(ddof=1)

    vol = daily_std * np.sqrt(TRADING_DAYS)

    sharpe = (
        period_returns.mean() / daily_std * np.sqrt(TRADING_DAYS)
        if pd.notna(daily_std) and daily_std > 0 else np.nan
    )


    drawdown = equity / equity.cummax() - 1

    return {
        "Observations": len(period_returns),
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

print("\nREBALANCING CONVENTION:")
print("Annual rebalance executes at the first trading session close; the previous portfolio earns that session return, and new holdings begin earning from the next session.")
print("At initial inception, the strategy holds cash during the first measured session and invests at that session close.")
print("\nIMPORTANT LIMITATIONS:")
print("1. The historical dataset is not a point-in-time NIFTY 50 universe; 65 raw symbols are consolidated using 16 candidate ticker transitions into 49 company identities.")
print("2. Stock returns are split/bonus adjusted, not dividend adjusted.")
print("3. Missing stock observations are treated as zero return for that session.")
print("4. Transaction costs are charged at the rebalance close using one-way turnover.")
print("5. Sharpe uses a zero risk-free rate.")
print("6. Historical ticker transitions are candidate mappings inferred from adjacent date ranges and require official corporate-history confirmation.")
print("7. NSE historical-data endpoints are undocumented and may change.")
