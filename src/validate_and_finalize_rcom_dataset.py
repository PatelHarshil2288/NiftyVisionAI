
from pathlib import Path
import json

import pandas as pd


# ---------------------------------------------------------
# PATHS
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    PROJECT_ROOT
    / "data/processed/recovered_nse_audit/rcom_combined"
    / "rcom_historical_combined.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data/processed/recovered_nse_audit"
    / "rcom_combined_validated_v2"
)

DATASET_FILE = OUTPUT_DIR / "rcom_historical_validated.csv"
AUDIT_FILE = OUTPUT_DIR / "rcom_transformation_audit.csv"
SUMMARY_FILE = OUTPUT_DIR / "rcom_validation_summary.json"


# ---------------------------------------------------------
# HELPERS
# ---------------------------------------------------------

def to_numeric(series):
    """Convert numeric strings safely, including comma separators."""
    return pd.to_numeric(
        series.astype("string").str.replace(",", "", regex=False),
        errors="coerce",
    )


def stop(message):
    raise RuntimeError(f"VALIDATION FAILED: {message}")


# ---------------------------------------------------------
# LOAD SOURCE
# ---------------------------------------------------------

print("=" * 65)
print("RCOM DATASET FINALISATION")
print("=" * 65)

if not INPUT_FILE.exists():
    stop(f"Input file not found: {INPUT_FILE}")

if OUTPUT_DIR.exists():
    stop(
        f"Output directory already exists. "
        f"No files were overwritten: {OUTPUT_DIR}"
    )

df = pd.read_csv(INPUT_FILE)

print(f"Input observations: {len(df)}")


# ---------------------------------------------------------
# STRUCTURAL VALIDATION
# ---------------------------------------------------------

required_columns = [
    "Date", "Symbol", "Series",
    "Prev Close", "Open", "High", "Low",
    "Last", "Close", "VWAP",
    "Volume", "Turnover", "Trades",
    "Source_Type", "Source_File", "Record_Status",
]

missing_columns = [
    col for col in required_columns if col not in df.columns
]

if missing_columns:
    stop(f"Missing columns: {missing_columns}")

if len(df) != 2558:
    stop(f"Expected 2558 observations, found {len(df)}")

if df["Date"].duplicated().any():
    stop("Duplicate dates detected")

if not df["Symbol"].eq("RCOM").all():
    stop("Unexpected symbols detected")

if not df["Series"].isin(["EQ", "BE"]).all():
    stop("Unexpected trading series detected")



# ---------------------------------------------------------
# NUMERIC STANDARDISATION
# ---------------------------------------------------------

numeric_columns = [
    "Prev Close", "Open", "High", "Low",
    "Last", "Close", "VWAP",
    "Volume", "Turnover", "Trades",
]

for col in numeric_columns:
    df[col] = to_numeric(df[col])

# Mandatory fields: these must never be missing.
mandatory_columns = [
    "Prev Close", "Open", "High", "Low",
    "Close", "Volume", "Turnover",
]

if df[mandatory_columns].isna().any().any():
    stop("Missing or non-numeric mandatory market values detected")


# Last is unavailable in the recovered BE Bhavcopy mapping.
# Trades are unavailable for some original EQ records.
# VWAP is missing in BE and will be derived below.
# Preserve these missing values rather than inventing data.

if (df["Close"] <= 0).any():
    stop("Non-positive closing prices detected")

if (df["Volume"] <= 0).any():
    stop("Non-positive trading volume detected")

if (df["Turnover"] <= 0).any():
    stop("Non-positive turnover detected")

if (df["Trades"].dropna() < 0).any():
    stop("Negative trade counts detected")

if (
    (df["High"] < df["Low"])
    | (df["High"] < df["Open"])
    | (df["High"] < df["Close"])
    | (df["Low"] > df["Open"])
    | (df["Low"] > df["Close"])
).any():
    stop("OHLC consistency check failed")


# ---------------------------------------------------------
# VWAP TRANSFORMATION
# ---------------------------------------------------------

df["VWAP_Source"] = ""

be_mask = df["Series"].eq("BE")
eq_mask = df["Series"].eq("EQ")

original_vwap = df["VWAP"].copy()

# Preserve source-reported EQ VWAP.
df.loc[eq_mask, "VWAP_Source"] = "SOURCE_REPORTED"

# Derive BE average traded price from turnover / volume.
df.loc[be_mask, "VWAP"] = (
    df.loc[be_mask, "Turnover"]
    / df.loc[be_mask, "Volume"]
)

df.loc[be_mask, "VWAP_Source"] = "DERIVED_TURNOVER_VOLUME"

# Validate all VWAP values against daily trading ranges.
tolerance = 0.000001

invalid_vwap = (
    (df["VWAP"] < df["Low"] - tolerance)
    | (df["VWAP"] > df["High"] + tolerance)
)

if invalid_vwap.any():
    stop(
        f"{int(invalid_vwap.sum())} VWAP values "
        "fall outside daily Low-High ranges"
    )

if df["VWAP"].isna().any():
    stop("Missing VWAP values remain")


# ---------------------------------------------------------
# RECORD STATUS AND FIELD-LEVEL METADATA
# ---------------------------------------------------------

duplicate_collapsed = (
    df["Record_Status"]
    .fillna("")
    .eq("EXACT_DUPLICATES_COLLAPSED")
)

missing_trades = df["Trades"].isna()
missing_last = df["Last"].isna()

# Overall record acceptance.
df["Record_Status"] = "VALID"

# Independent field-level availability.
df["Trades_Status"] = "AVAILABLE"
df.loc[missing_trades, "Trades_Status"] = "UNAVAILABLE"

df["Last_Status"] = "AVAILABLE"
df.loc[missing_last, "Last_Status"] = "UNAVAILABLE"

# Preserve duplicate history independently.
df["Duplicate_Status"] = "NO_DUPLICATE_COLLAPSE"
df.loc[
    duplicate_collapsed,
    "Duplicate_Status"
] = "EXACT_DUPLICATES_COLLAPSED"

if duplicate_collapsed.sum() != 3:
    stop(
        "Expected 3 duplicate-collapse audit records, "
        f"found {int(duplicate_collapsed.sum())}"
    )

# VWAP source classification is maintained separately.
df["VWAP_Source"] = ""
df.loc[eq_mask, "VWAP_Source"] = "SOURCE_REPORTED"
df.loc[be_mask, "VWAP_Source"] = "DERIVED_TURNOVER_VOLUME"


# ---------------------------------------------------------
# SOURCE AND SERIES CHECKS
# ---------------------------------------------------------

if df["Source_Type"].isna().any():
    stop("Missing source type")

if df["Source_File"].isna().any():
    stop("Missing source file")

if not df.loc[eq_mask, "VWAP_Source"].eq("SOURCE_REPORTED").all():
    stop("EQ VWAP source classification failed")

if not df.loc[be_mask, "VWAP_Source"].eq(
    "DERIVED_TURNOVER_VOLUME"
).all():
    stop("BE VWAP source classification failed")

if len(df[eq_mask]) != 2367:
    stop("Unexpected EQ record count")

if len(df[be_mask]) != 191:
    stop("Unexpected BE record count")


# ---------------------------------------------------------
# TRANSFORMATION AUDIT
# ---------------------------------------------------------


# ---------------------------------------------------------
# TRANSFORMATION AUDIT
# ---------------------------------------------------------

audit = df[
    [
        "Date",
        "Symbol",
        "Series",
        "Source_Type",
        "Source_File",
        "VWAP_Source",
        "Record_Status",
        "Trades_Status",
        "Last_Status",
        "Duplicate_Status",
    ]
].copy()

audit["Original_VWAP"] = original_vwap
audit["Final_VWAP"] = df["VWAP"]
audit["Turnover"] = df["Turnover"]
audit["Volume"] = df["Volume"]

audit["Transformation"] = "NO_VWAP_CHANGE"

audit.loc[
    be_mask,
    "Transformation"
] = "TURNOVER_DIVIDED_BY_VOLUME"


audit["Original_VWAP"] = original_vwap
audit["Final_VWAP"] = df["VWAP"]
audit["Turnover"] = df["Turnover"]
audit["Volume"] = df["Volume"]

audit["Transformation"] = "NO_VWAP_CHANGE"

audit.loc[
    be_mask,
    "Transformation"
] = "TURNOVER_DIVIDED_BY_VOLUME"


# ---------------------------------------------------------
# SUMMARY AND METADATA VALIDATION
# ---------------------------------------------------------

summary = {
    "dataset": "RCOM historical validated dataset v2",
    "input_file": str(INPUT_FILE),
    "output_file": str(DATASET_FILE),

    "total_records": int(len(df)),
    "unique_dates": int(df["Date"].nunique()),

    "eq_records": int(eq_mask.sum()),
    "be_records": int(be_mask.sum()),

    "duplicate_collapsed_records": int(duplicate_collapsed.sum()),

    "missing_vwap": int(df["VWAP"].isna().sum()),
    "vwap_outside_daily_range": int(invalid_vwap.sum()),

    "missing_last": int(df["Last"].isna().sum()),
    "missing_trades": int(df["Trades"].isna().sum()),

    "trades_unavailable_status": int(
        df["Trades_Status"].eq("UNAVAILABLE").sum()
    ),
    "last_unavailable_status": int(
        df["Last_Status"].eq("UNAVAILABLE").sum()
    ),
    "duplicate_status_count": int(
        df["Duplicate_Status"].eq("EXACT_DUPLICATES_COLLAPSED").sum()
    ),

    "eq_vwap_source": "SOURCE_REPORTED",
    "be_vwap_source": "DERIVED_TURNOVER_VOLUME",

    "missing_record_status": int(df["Record_Status"].isna().sum()),
    "missing_trades_status": int(df["Trades_Status"].isna().sum()),
    "missing_last_status": int(df["Last_Status"].isna().sum()),
    "missing_duplicate_status": int(df["Duplicate_Status"].isna().sum()),

    "validation_result": "PASSED",
}

# Expected metadata counts.
expected_counts = {
    "total_records": 2558,
    "unique_dates": 2558,
    "eq_records": 2367,
    "be_records": 191,
    "duplicate_collapsed_records": 3,
    "missing_vwap": 0,
    "vwap_outside_daily_range": 0,
    "missing_last": 191,
    "missing_trades": 102,
    "trades_unavailable_status": 102,
    "last_unavailable_status": 191,
    "duplicate_status_count": 3,
    "missing_record_status": 0,
    "missing_trades_status": 0,
    "missing_last_status": 0,
    "missing_duplicate_status": 0,
}

for key, expected in expected_counts.items():
    actual = summary[key]

    if actual != expected:
        stop(
            f"Metadata validation failed for {key}: "
            f"expected {expected}, found {actual}"
        )

if not df["Record_Status"].eq("VALID").all():
    stop("One or more records are not classified as VALID")

if not df.loc[eq_mask, "VWAP_Source"].eq("SOURCE_REPORTED").all():
    stop("EQ VWAP source classification failed")

if not df.loc[be_mask, "VWAP_Source"].eq(
    "DERIVED_TURNOVER_VOLUME"
).all():
    stop("BE VWAP source classification failed")


# ---------------------------------------------------------
# SAVE - ONLY AFTER ALL VALIDATIONS PASS
# ---------------------------------------------------------

OUTPUT_DIR.mkdir(parents=True, exist_ok=False)

df.to_csv(DATASET_FILE, index=False)
audit.to_csv(AUDIT_FILE, index=False)

with open(SUMMARY_FILE, "w", encoding="utf-8") as file:
    json.dump(summary, file, indent=4)


# ---------------------------------------------------------
# FINAL REPORT
# ---------------------------------------------------------

print("\n" + "=" * 65)
print("RCOM DATASET FINALISATION COMPLETED")
print("=" * 65)

for key, value in summary.items():
    print(f"{key}: {value}")

print("\nOUTPUT DIRECTORY:")
print(OUTPUT_DIR)

print("\nOriginal combined dataset was not modified.")
print("Raw NSE source files were not modified.")
print("Main NIFTY 50 adjusted-price dataset was not modified.")
