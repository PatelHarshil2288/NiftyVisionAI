
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = ROOT / "data" / "processed" / "nifty50_adjusted_prices.csv"
OUTPUT_FILE = ROOT / "data" / "processed" / "adjusted_price_anomalies.csv"
SOURCE_DIAGNOSTIC_FILE = (
    ROOT
    / "data"
    / "processed"
    / "source_prev_close_diagnostics.csv"
)


# Validation thresholds
RETURN_THRESHOLD = 0.25
GAP_THRESHOLD = 0.20
SOURCE_PREV_CLOSE_THRESHOLD = 0.05

# Gaps longer than 7 calendar days are classified separately.
MAX_CALENDAR_DAYS_FOR_DAILY_CHECK = 7


# Load adjusted price data
df = pd.read_csv(INPUT_FILE)
df["Date"] = pd.to_datetime(df["Date"])

price_columns = ["Prev Close", "Open", "High", "Low", "Close"]

for column in price_columns:
    df[column] = pd.to_numeric(df[column], errors="coerce")

df = df.sort_values(["Symbol", "Date"]).copy()


# Get the previous available observation for each symbol
grouped = df.groupby("Symbol", sort=False)

df["Previous_Date"] = grouped["Date"].shift(1)
df["Previous_Adjusted_Close"] = grouped["Close"].shift(1)

df["Calendar_Gap_Days"] = (
    df["Date"] - df["Previous_Date"]
).dt.days

df["No_Previous_Observation"] = df["Previous_Date"].isna()


# Validate previous close
valid_previous_close = (
    df["Previous_Adjusted_Close"].notna()
    & (df["Previous_Adjusted_Close"] > 0)
)


# Return between consecutive available observations
df["Adjusted_Return_Between_Observations"] = np.where(
    valid_previous_close,
    df["Close"] / df["Previous_Adjusted_Close"] - 1,
    np.nan,
)

# Classify observation intervals by calendar-day gap

normal_interval = (
    valid_previous_close
    & df["Calendar_Gap_Days"].le(7)
)

extended_interval = (
    valid_previous_close
    & df["Calendar_Gap_Days"].gt(7)
    & df["Calendar_Gap_Days"].le(30)
)

major_coverage_gap = (
    valid_previous_close
    & df["Calendar_Gap_Days"].gt(30)
)
# Daily returns for normal observation intervals
df["Adjusted_Daily_Return"] = np.where(
    normal_interval,
    df["Adjusted_Return_Between_Observations"],
    np.nan,
)

# Multi-day returns for extended intervals (8–30 days)
df["MultiDay_Return"] = np.where(
    extended_interval,
    df["Adjusted_Return_Between_Observations"],
    np.nan,
)

# Opening gap against the previous actual adjusted close
valid_open = df["Open"].notna()

df["Adjusted_Overnight_Gap"] = np.where(
    normal_interval & valid_open,
    df["Open"] / df["Previous_Adjusted_Close"] - 1,
    np.nan,
)


# Opening gap after a long data gap
df["MultiDay_Opening_Gap"] = np.where(
    extended_interval & valid_open,
    df["Open"] / df["Previous_Adjusted_Close"] - 1,
    np.nan,
)


# Compare source Prev Close with the previous adjusted Close.
# Only compare when the previous observation is recent enough.
# This is diagnostic only; it does not change any prices.

valid_source_prev_close = (
    normal_interval
    & df["Prev Close"].notna()
    & (df["Prev Close"] > 0)
)

df["Source_Prev_Close_Discrepancy"] = np.where(
    valid_source_prev_close,
    df["Prev Close"] / df["Previous_Adjusted_Close"] - 1,
    np.nan,
)

# Create validation flags
df["Return_Flag"] = (
    df["Adjusted_Daily_Return"].abs() >= RETURN_THRESHOLD
)

df["Gap_Flag"] = (
    df["Adjusted_Overnight_Gap"].abs() >= GAP_THRESHOLD
)

df["MultiDay_Return_Flag"] = (
    df["MultiDay_Return"].abs() >= RETURN_THRESHOLD
)

df["MultiDay_Gap_Flag"] = (
    df["MultiDay_Opening_Gap"].abs() >= GAP_THRESHOLD
)

df["Source_Prev_Close_Flag"] = (
    df["Source_Prev_Close_Discrepancy"].abs()
    >= SOURCE_PREV_CLOSE_THRESHOLD
)

# Save source Prev Close discrepancies separately.
# Major historical coverage gaps: more than 30 calendar days.
# These are coverage diagnostics, not market-return anomalies.

coverage_gap_columns = [
    "Date",
    "Symbol",
    "Previous_Date",
    "Calendar_Gap_Days",
    "Previous_Adjusted_Close",
    "Prev Close",
    "Open",
    "Close",
]

coverage_gaps = df.loc[
    major_coverage_gap,
    coverage_gap_columns,
].sort_values(["Date", "Symbol"])

COVERAGE_GAP_FILE = (
    ROOT / "data" / "processed" / "major_coverage_gaps.csv"
)

coverage_gaps["Coverage_Status"] = "SOURCE_DATA_GAP"

coverage_gaps["Interpretation"] = (
    "No source observations between previous and current dates; "
    "price continuity remains unresolved."
)

coverage_gaps.to_csv(COVERAGE_GAP_FILE, index=False)


# These are diagnostic field mismatches, not price anomalies.

source_diagnostics = df.loc[
    df["Source_Prev_Close_Flag"]
].copy()

source_diagnostic_columns = [
    "Date",
    "Symbol",
    "Previous_Date",
    "Calendar_Gap_Days",
    "Previous_Adjusted_Close",
    "Prev Close",
    "Source_Prev_Close_Discrepancy",
]

source_diagnostics = source_diagnostics[
    source_diagnostic_columns
].sort_values(["Date", "Symbol"])

source_diagnostics.to_csv(
    SOURCE_DIAGNOSTIC_FILE,
    index=False,
)


# Keep rows that triggered at least one diagnostic flag
anomaly_mask = (
    df["Return_Flag"]
    | df["Gap_Flag"]
    | df["MultiDay_Return_Flag"]
    | df["MultiDay_Gap_Flag"]
)


anomalies = df.loc[anomaly_mask].copy()


# Select output columns
output_columns = [
    "Date",
    "Symbol",
    "Previous_Date",
    "Calendar_Gap_Days",
    "Previous_Adjusted_Close",
    "Prev Close",
    "Open",
    "High",
    "Low",
    "Close",
    "Adjusted_Return_Between_Observations",
    "Adjusted_Daily_Return",
    "Adjusted_Overnight_Gap",
    "MultiDay_Return",
    "MultiDay_Opening_Gap",
    "Source_Prev_Close_Discrepancy",
    "No_Previous_Observation",
    "Return_Flag",
    "Gap_Flag",
    "MultiDay_Return_Flag",
    "MultiDay_Gap_Flag",
    "Source_Prev_Close_Flag",
]

anomalies = anomalies[output_columns].sort_values(
    ["Date", "Symbol"]
)


# Save anomaly report
anomalies.to_csv(OUTPUT_FILE, index=False)


# Print validation summary
print("Adjusted-price validation complete.")
print(f"Rows scanned: {len(df):,}")
print(f"Anomaly rows: {len(anomalies):,}")
print(
    f"Extended interval rows (8–30 days): "
    f"{int(extended_interval.sum()):,}"
)
print(
    f"Major coverage gaps (>30 days): "
    f"{int(major_coverage_gap.sum()):,}"
)

print(f"Daily return flags: {int(df['Return_Flag'].sum()):,}")
print(f"Opening gap flags: {int(df['Gap_Flag'].sum()):,}")
print(
    "Multi-day return flags: "
    f"{int(df['MultiDay_Return_Flag'].sum()):,}"
)
print(
    "Multi-day opening gap flags: "
    f"{int(df['MultiDay_Gap_Flag'].sum()):,}"
)
print(
    "Source Prev Close discrepancy flags: "
    f"{int(df['Source_Prev_Close_Flag'].sum()):,}"
)
print(f"Output file: {OUTPUT_FILE}")
print(f"Source diagnostics: {SOURCE_DIAGNOSTIC_FILE}")
print(f"Coverage gap report: {COVERAGE_GAP_FILE}")

print()
print("Flags identify records for review; they do not prove bad data.")
print("Prices are split/bonus-scale adjusted, not dividend-adjusted.")
