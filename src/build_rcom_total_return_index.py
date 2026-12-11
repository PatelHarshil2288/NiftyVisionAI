
from pathlib import Path
import json

import numpy as np
import pandas as pd


# =========================================================
# PROJECT PATHS
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_DIR = (
    PROJECT_ROOT
    / "data/processed/recovered_nse_audit"
    / "rcom_combined_validated_v2"
)

PRICE_FILE = INPUT_DIR / "rcom_historical_validated.csv"
DIVIDEND_FILE = INPUT_DIR / "rcom_dividend_register.csv"

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data/processed/recovered_nse_audit"
    / "rcom_total_return_v1"
)

TRI_FILE = OUTPUT_DIR / "rcom_total_return_index.csv"
DIVIDEND_AUDIT_FILE = OUTPUT_DIR / "rcom_dividend_event_audit.csv"
SUMMARY_FILE = OUTPUT_DIR / "rcom_total_return_summary.json"


# =========================================================
# CONFIGURATION
# =========================================================

BASE_INDEX_VALUE = 100.0
ANNUALIZATION_DAYS = 252
TOLERANCE = 0.011


def stop(message):
    raise RuntimeError(message)


# =========================================================
# INPUT VALIDATION
# =========================================================

print("=" * 65)
print("RCOM TOTAL RETURN INDEX - V1")
print("=" * 65)

if not PRICE_FILE.exists():
    stop(f"Price dataset not found: {PRICE_FILE}")

if not DIVIDEND_FILE.exists():
    stop(f"Dividend register not found: {DIVIDEND_FILE}")

if OUTPUT_DIR.exists():
    stop(
        "Output directory already exists. "
        "Nothing will be overwritten: "
        f"{OUTPUT_DIR}"
    )

prices = pd.read_csv(PRICE_FILE)
dividends = pd.read_csv(DIVIDEND_FILE)

required_price_columns = [
    "Date",
    "Symbol",
    "Series",
    "Prev Close",
    "Close",
    "Record_Status",
]

required_dividend_columns = [
    "Symbol",
    "Ex_Date",
    "Dividend_Per_Share",
    "Currency",
    "Verification_Status",
]

for column in required_price_columns:
    if column not in prices.columns:
        stop(f"Missing price column: {column}")

for column in required_dividend_columns:
    if column not in dividends.columns:
        stop(f"Missing dividend column: {column}")

prices["Date"] = pd.to_datetime(
    prices["Date"], errors="coerce"
)

dividends["Ex_Date"] = pd.to_datetime(
    dividends["Ex_Date"], errors="coerce"
)

prices["Prev Close"] = pd.to_numeric(
    prices["Prev Close"], errors="coerce"
)

prices["Close"] = pd.to_numeric(
    prices["Close"], errors="coerce"
)

dividends["Dividend_Per_Share"] = pd.to_numeric(
    dividends["Dividend_Per_Share"], errors="coerce"
)

if prices["Date"].isna().any():
    stop("Invalid dates in price dataset")

if dividends["Ex_Date"].isna().any():
    stop("Invalid dividend ex-dates")

if prices["Symbol"].ne("RCOM").any():
    stop("Unexpected symbol found in price dataset")

if dividends["Symbol"].ne("RCOM").any():
    stop("Unexpected symbol found in dividend register")

if prices["Date"].duplicated().any():
    stop("Duplicate price dates detected")

if dividends["Ex_Date"].duplicated().any():
    stop("Duplicate dividend ex-dates detected")

if prices[["Close"]].isna().any().any():
    stop("Missing closing prices detected")

if (prices["Close"] <= 0).any():
    stop("Non-positive closing prices detected")

if (prices["Prev Close"].dropna() <= 0).any():
    stop("Non-positive previous closing prices detected")

if (dividends["Dividend_Per_Share"] <= 0).any():
    stop("Invalid dividend amounts detected")

if not prices["Record_Status"].eq("VALID").all():
    stop("Price dataset contains non-VALID records")


# =========================================================
# SORT AND PRICE CONTINUITY VALIDATION
# =========================================================

prices = (
    prices.sort_values("Date")
    .reset_index(drop=True)
)

prices["Previous_Row_Close"] = prices["Close"].shift(1)

continuity_difference = (
    prices["Prev Close"]
    - prices["Previous_Row_Close"]
).abs()

continuity_mismatch = (
    continuity_difference.iloc[1:] > TOLERANCE
)

if continuity_mismatch.any():
    stop(
        "Previous-close continuity failed: "
        f"{int(continuity_mismatch.sum())} mismatches"
    )

if prices.iloc[0]["Prev Close"] != prices.iloc[0]["Prev Close"]:
    print("Warning: first-row Prev Close unavailable")


# =========================================================
# DIVIDEND DATE VALIDATION
# =========================================================

price_dates = set(prices["Date"])
dividend_dates = set(dividends["Ex_Date"])

unmatched_dates = dividend_dates - price_dates

if unmatched_dates:
    stop(
        "Dividend ex-dates missing from price history: "
        f"{sorted(unmatched_dates)}"
    )

if not dividends["Currency"].eq("INR").all():
    stop("Unexpected dividend currency detected")

if not dividends["Verification_Status"].str.contains(
    "EX_DATE_AND_AMOUNT_CORROBORATED",
    case=False,
    na=False,
).all():
    stop("Dividend verification status is insufficient")


# =========================================================
# DIVIDEND MAPPING
# =========================================================

dividend_map = (
    dividends
    .set_index("Ex_Date")["Dividend_Per_Share"]
)

prices["Dividend_Per_Share"] = (
    prices["Date"]
    .map(dividend_map)
    .fillna(0.0)
)

prices["Dividend_Event"] = (
    prices["Dividend_Per_Share"] > 0
)

if prices["Dividend_Event"].sum() != len(dividends):
    stop("Dividend event mapping count mismatch")


# =========================================================
# DAILY RETURN CALCULATIONS
# =========================================================

prices["Price_Return"] = (
    prices["Close"] / prices["Prev Close"]
) - 1

prices["Total_Return"] = (
    (
        prices["Close"]
        + prices["Dividend_Per_Share"]
    )
    / prices["Prev Close"]
) - 1

# First observation establishes the base index.
prices.loc[0, "Price_Return"] = 0.0
prices.loc[0, "Total_Return"] = 0.0

if prices.loc[0, "Dividend_Event"]:
    stop("First observation cannot contain a dividend event")

if prices[["Price_Return", "Total_Return"]].isna().any().any():
    stop("Missing return values detected")

if not np.isfinite(
    prices[["Price_Return", "Total_Return"]].to_numpy()
).all():
    stop("Infinite or invalid returns detected")


# =========================================================
# INDEX CONSTRUCTION
# =========================================================

prices["Price_Index"] = (
    BASE_INDEX_VALUE
    * (1 + prices["Price_Return"]).cumprod()
)

prices["Total_Return_Index"] = (
    BASE_INDEX_VALUE
    * (1 + prices["Total_Return"]).cumprod()
)


# =========================================================
# INDEX VALIDATION
# =========================================================

if not np.isfinite(
    prices[["Price_Index", "Total_Return_Index"]].to_numpy()
).all():
    stop("Invalid index values detected")

if (prices["Price_Index"] <= 0).any():
    stop("Non-positive price index detected")

if (prices["Total_Return_Index"] <= 0).any():
    stop("Non-positive total return index detected")

if abs(prices.iloc[0]["Price_Index"] - 100.0) > 1e-10:
    stop("Price index base validation failed")

if abs(prices.iloc[0]["Total_Return_Index"] - 100.0) > 1e-10:
    stop("Total return index base validation failed")

if (
    prices["Total_Return_Index"].iloc[-1]
    < prices["Price_Index"].iloc[-1]
):
    stop("Total return index unexpectedly below price index")


# =========================================================
# PERFORMANCE METRICS
# =========================================================

start_date = prices["Date"].iloc[0]
end_date = prices["Date"].iloc[-1]

elapsed_days = (end_date - start_date).days

if elapsed_days <= 0:
    stop("Invalid performance calculation period")

years = elapsed_days / 365.25

price_final = float(prices["Price_Index"].iloc[-1])
total_final = float(prices["Total_Return_Index"].iloc[-1])

price_cagr = (
    (price_final / BASE_INDEX_VALUE) ** (1 / years) - 1
)

total_cagr = (
    (total_final / BASE_INDEX_VALUE) ** (1 / years) - 1
)

price_volatility = (
    prices["Price_Return"].iloc[1:].std()
    * np.sqrt(ANNUALIZATION_DAYS)
)

total_volatility = (
    prices["Total_Return"].iloc[1:].std()
    * np.sqrt(ANNUALIZATION_DAYS)
)

prices["Price_Peak"] = prices["Price_Index"].cummax()
prices["Total_Return_Peak"] = (
    prices["Total_Return_Index"].cummax()
)

prices["Price_Drawdown"] = (
    prices["Price_Index"] / prices["Price_Peak"]
) - 1

prices["Total_Return_Drawdown"] = (
    prices["Total_Return_Index"]
    / prices["Total_Return_Peak"]
) - 1


# =========================================================
# DIVIDEND EVENT AUDIT
# =========================================================

dividend_audit = prices.loc[
    prices["Dividend_Event"],
    [
        "Date",
        "Prev Close",
        "Close",
        "Dividend_Per_Share",
        "Price_Return",
        "Total_Return",
        "Price_Index",
        "Total_Return_Index",
    ],
].copy()

dividend_audit = dividend_audit.rename(
    columns={"Date": "Ex_Date"}
)

dividend_audit = dividend_audit.merge(
    dividends[
        [
            "Ex_Date",
            "Record_Date",
            "Verification_Source",
            "Source_URL",
            "Verification_Status",
        ]
    ],
    on="Ex_Date",
    how="left",
    validate="one_to_one",
)


# =========================================================
# SUMMARY
# =========================================================

summary = {
    "dataset": "RCOM provisional research total return index",
    "version": "V1",
    "status": "PROVISIONAL_RESEARCH_TRI",

    "start_date": start_date.strftime("%Y-%m-%d"),
    "end_date": end_date.strftime("%Y-%m-%d"),
    "observations": int(len(prices)),

    "base_index_value": BASE_INDEX_VALUE,

    "dividend_events": int(len(dividends)),
    "total_dividend_per_share": float(
        dividends["Dividend_Per_Share"].sum()
    ),

    "price_index_final": price_final,
    "total_return_index_final": total_final,

    "price_cumulative_return": (
        price_final / BASE_INDEX_VALUE
    ) - 1,

    "total_return_cumulative_return": (
        total_final / BASE_INDEX_VALUE
    ) - 1,

    "price_cagr": float(price_cagr),
    "total_return_cagr": float(total_cagr),

    "price_annualized_volatility": float(price_volatility),
    "total_return_annualized_volatility": float(total_volatility),

    "price_maximum_drawdown": float(
        prices["Price_Drawdown"].min()
    ),

    "total_return_maximum_drawdown": float(
        prices["Total_Return_Drawdown"].min()
    ),

    "previous_close_mismatches": int(
        continuity_mismatch.sum()
    ),

    "missing_price_returns": int(
        prices["Price_Return"].isna().sum()
    ),

    "missing_total_returns": int(
        prices["Total_Return"].isna().sum()
    ),

    "dividend_record_dates_verified": False,

    "dividend_reinvestment_method": (
        "Dividend added to ex-date closing value"
    ),

    "limitations": [
        "Dividend ex-dates and amounts require primary-source verification.",
        "Dividend register may not be exhaustive.",
        "Taxes and transaction costs excluded.",
        "Historical index membership is not established.",
        "EQ and BE series identities are preserved.",
        "Not an official exchange-published total return index."
    ],
}


# =========================================================
# SAVE AFTER ALL VALIDATIONS
# =========================================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=False)

export_columns = [
    "Date",
    "Symbol",
    "Series",
    "Close",
    "Prev Close",
    "Dividend_Per_Share",
    "Dividend_Event",
    "Price_Return",
    "Total_Return",
    "Price_Index",
    "Total_Return_Index",
    "Price_Drawdown",
    "Total_Return_Drawdown",
]

prices[export_columns].to_csv(
    TRI_FILE,
    index=False,
)

dividend_audit.to_csv(
    DIVIDEND_AUDIT_FILE,
    index=False,
)

with open(SUMMARY_FILE, "w", encoding="utf-8") as file:
    json.dump(summary, file, indent=4)


# =========================================================
# FINAL REPORT
# =========================================================

print("\n" + "=" * 65)
print("RCOM TOTAL RETURN INDEX COMPLETED")
print("=" * 65)

for key, value in summary.items():
    print(f"{key}: {value}")

print("\nOUTPUT DIRECTORY:")
print(OUTPUT_DIR)

print("\nOriginal RCOM v2 dataset was not modified.")
print("Original dividend register was not modified.")
print("Main NIFTY 50 dataset was not modified.")

