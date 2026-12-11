
from pathlib import Path
import pandas as pd
import numpy as np
import sys
import traceback

# ============================================================
# NIFTYVISIONAI — COMPREHENSIVE DATA FOUNDATION AUDIT
# Purpose: Establish the authoritative data foundation
# Original files are READ-ONLY. No source data is modified.
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORT_DIR = PROJECT_ROOT / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

REPORT_FILE = REPORT_DIR / "data_foundation_audit.txt"

RAW_CANDIDATES = [
    RAW_DIR / "NIFTY50_all.csv",
    RAW_DIR / "NIFTY50_all(1).csv",
]

ADJUSTED_CANDIDATES = [
    PROCESSED_DIR / "nifty50_adjusted_prices.csv",
]

EVENT_CANDIDATES = [
    PROCESSED_DIR / "corporate_action_events.csv",
    RAW_DIR / "corporate_action_events.csv",
]

PRICE_COLUMNS = [
    "Open", "High", "Low", "Close",
    "Last", "VWAP", "Prev Close"
]

lines = []
issues = []
warnings = []

def log(message=""):
    print(message)
    lines.append(str(message))

def find_file(candidates, fallback_dir=None, pattern=None):
    for path in candidates:
        if path.exists():
            return path

    if fallback_dir and fallback_dir.exists() and pattern:
        matches = list(fallback_dir.rglob(pattern))
        if len(matches) == 1:
            return matches[0]

    return None

def section(title):
    log("\n" + "=" * 75)
    log(title)
    log("=" * 75)

def check(condition, success_message, failure_message):
    if condition:
        log("[PASS] " + success_message)
    else:
        log("[FAIL] " + failure_message)
        issues.append(failure_message)

try:
    log("NIFTYVISIONAI DATA FOUNDATION AUDIT")
    log("Project root: " + str(PROJECT_ROOT))
    log("Python version: " + sys.version.split()[0])
    log("Pandas version: " + pd.__version__)
    log("NumPy version: " + np.__version__)

    # --------------------------------------------------------
    # 1. LOCATE SOURCE FILES
    # --------------------------------------------------------

    section("1. SOURCE FILE DISCOVERY")

    raw_file = find_file(
        RAW_CANDIDATES, RAW_DIR, "NIFTY50_all*.csv"
    )

    adjusted_file = find_file(
        ADJUSTED_CANDIDATES, PROCESSED_DIR,
        "nifty50_adjusted_prices.csv"
    )

    event_file = find_file(
        EVENT_CANDIDATES, PROCESSED_DIR,
        "corporate_action_events.csv"
    )

    for name, path in [
        ("Raw dataset", raw_file),
        ("Adjusted dataset", adjusted_file),
        ("Corporate-action register", event_file),
    ]:
        if path:
            log(f"[FOUND] {name}: {path}")
        else:
            log(f"[MISSING] {name}")
            warnings.append(f"{name} was not found.")

    if raw_file is None or adjusted_file is None:
        raise FileNotFoundError(
            "Raw or adjusted dataset missing. "
            "Check the expected data/raw and data/processed paths."
        )

    # --------------------------------------------------------
    # 2. LOAD DATA
    # --------------------------------------------------------

    section("2. DATA LOADING")

    raw = pd.read_csv(raw_file, low_memory=False)
    adjusted = pd.read_csv(adjusted_file, low_memory=False)

    raw.columns = raw.columns.str.strip()
    adjusted.columns = adjusted.columns.str.strip()

    if event_file:
        events = pd.read_csv(event_file, low_memory=False)
        events.columns = events.columns.str.strip()
    else:
        events = None

    log(f"Raw shape: {raw.shape}")
    log(f"Adjusted shape: {adjusted.shape}")
    log(f"Raw columns: {raw.columns.tolist()}")
    log(f"Adjusted columns: {adjusted.columns.tolist()}")

    check(
        list(raw.columns) == list(adjusted.columns),
        "Raw and adjusted column structures match.",
        "Raw and adjusted column structures differ."
    )

    # --------------------------------------------------------
    # 3. BASIC DATASET STRUCTURE
    # --------------------------------------------------------

    section("3. BASIC DATASET STRUCTURE")

    required = {"Date", "Symbol", "Close"}

    check(
        required.issubset(raw.columns),
        "Raw dataset contains Date, Symbol and Close.",
        "Raw dataset is missing required columns."
    )

    check(
        required.issubset(adjusted.columns),
        "Adjusted dataset contains Date, Symbol and Close.",
        "Adjusted dataset is missing required columns."
    )

    for name, df in [("RAW", raw), ("ADJUSTED", adjusted)]:
        log(f"\n{name} DATASET")
        log(f"Rows: {len(df):,}")
        log(f"Columns: {len(df.columns)}")
        log(f"Unique symbols: {df['Symbol'].nunique()}")
        log(f"Missing values: {int(df.isna().sum().sum()):,}")

        df["Date"] = pd.to_datetime(
            df["Date"], errors="coerce"
        )

        log(f"Invalid dates: {df['Date'].isna().sum():,}")
        log(f"Date range: {df['Date'].min()} to {df['Date'].max()}")
        log(f"Unique symbols: {sorted(df['Symbol'].dropna().astype(str).unique())}")

        log("\nMissing values by column:")
        for col, count in df.isna().sum().items():
            if count:
                log(f"  {col}: {count:,}")

    # --------------------------------------------------------
    # 4. DATE-SYMBOL KEY INTEGRITY
    # --------------------------------------------------------

    section("4. DATE-SYMBOL KEY INTEGRITY")

    raw_duplicates = raw.duplicated(
        ["Date", "Symbol"], keep=False
    ).sum()

    adjusted_duplicates = adjusted.duplicated(
        ["Date", "Symbol"], keep=False
    ).sum()

    log(f"Raw duplicate Date-Symbol rows: {raw_duplicates}")
    log(f"Adjusted duplicate Date-Symbol rows: {adjusted_duplicates}")

    check(
        raw_duplicates == 0,
        "Raw Date-Symbol keys are unique.",
        "Duplicate Date-Symbol keys exist in raw data."
    )

    check(
        adjusted_duplicates == 0,
        "Adjusted Date-Symbol keys are unique.",
        "Duplicate Date-Symbol keys exist in adjusted data."
    )

    raw_keys = pd.MultiIndex.from_frame(
        raw[["Date", "Symbol"]]
    )
    adjusted_keys = pd.MultiIndex.from_frame(
        adjusted[["Date", "Symbol"]]
    )

    raw_only = raw_keys.difference(adjusted_keys)
    adjusted_only = adjusted_keys.difference(raw_keys)

    log(f"Keys only in raw: {len(raw_only):,}")
    log(f"Keys only in adjusted: {len(adjusted_only):,}")

    check(
        len(raw_only) == 0 and len(adjusted_only) == 0,
        "Raw and adjusted datasets have identical keys.",
        "Raw and adjusted datasets have mismatched keys."
    )

    # --------------------------------------------------------
    # 5. NUMERIC AND OHLC VALIDATION
    # --------------------------------------------------------

    section("5. NUMERIC AND OHLC VALIDATION")

    for name, df in [("RAW", raw), ("ADJUSTED", adjusted)]:
        log(f"\n{name} numeric checks")

        for col in PRICE_COLUMNS:
            if col not in df.columns:
                continue

            values = pd.to_numeric(df[col], errors="coerce")
            invalid = values.isna().sum()
            nonpositive = (values.dropna() <= 0).sum()

            log(
                f"{col}: invalid/non-numeric={invalid:,}, "
                f"non-positive={nonpositive:,}"
            )

        available = [
            c for c in ["Open", "High", "Low", "Close"]
            if c in df.columns
        ]

        if len(available) == 4:
            prices = df[available].apply(
                pd.to_numeric, errors="coerce"
            )

            bad_high = (
                prices["High"] <
                prices[["Open", "Low", "Close"]].max(axis=1)
            ).sum()

            bad_low = (
                prices["Low"] >
                prices[["Open", "High", "Close"]].min(axis=1)
            ).sum()

            log(f"OHLC High inconsistencies: {bad_high:,}")
            log(f"OHLC Low inconsistencies: {bad_low:,}")

    # --------------------------------------------------------
    # 6. RAW VS ADJUSTED PRICE RECONCILIATION
    # --------------------------------------------------------

    section("6. RAW VS ADJUSTED PRICE RECONCILIATION")

    merged = raw.merge(
        adjusted,
        on=["Date", "Symbol"],
        how="inner",
        suffixes=("_raw", "_adjusted"),
        validate="one_to_one"
    )

    log(f"Matched rows: {len(merged):,}")

    ratio_columns = [
        c for c in PRICE_COLUMNS
        if c in raw.columns and c in adjusted.columns
    ]

    if "Close" in ratio_columns:
        raw_close = pd.to_numeric(
            merged["Close_raw"], errors="coerce"
        )
        adj_close = pd.to_numeric(
            merged["Close_adjusted"], errors="coerce"
        )

        valid = (
            raw_close.notna()
            & adj_close.notna()
            & (raw_close != 0)
            & (adj_close != 0)
        )

        merged["Close_Adjustment_Ratio"] = np.nan
        merged.loc[valid, "Close_Adjustment_Ratio"] = (
            raw_close[valid] / adj_close[valid]
        )

        ratios = merged.loc[
            valid, "Close_Adjustment_Ratio"
        ]

        log(f"Valid close ratios: {len(ratios):,}")
        log(f"Unique close ratios (rounded 8 decimals): {ratios.round(8).nunique():,}")
        log(f"Minimum close ratio: {ratios.min():.10f}")
        log(f"Maximum close ratio: {ratios.max():.10f}")

        ratio_summary = (
            merged.loc[valid]
            .groupby("Symbol")["Close_Adjustment_Ratio"]
            .agg(["min", "max", "nunique"])
        )

        varying = ratio_summary[
            ratio_summary["nunique"] > 1
        ]

        log(f"Symbols with multiple adjustment ratios: {len(varying)}")

        if len(varying):
            log("Sample varying-ratio symbols:")
            log(varying.head(20).to_string())

    # Check non-price fields for unexpected differences
    section("7. NON-PRICE FIELD RECONCILIATION")

    excluded = set(["Date", "Symbol"] + PRICE_COLUMNS)
    common_nonprice = [
        c for c in raw.columns
        if c in adjusted.columns and c not in excluded
    ]

    nonprice_differences = {}

    for col in common_nonprice:
        a = merged[f"{col}_raw"]
        b = merged[f"{col}_adjusted"]

        equal = (
            a.eq(b)
            | (a.isna() & b.isna())
        )

        count = int((~equal).sum())
        nonprice_differences[col] = count

        log(f"{col}: differing rows = {count:,}")

    check(
        all(v == 0 for v in nonprice_differences.values()),
        "All common non-price fields match.",
        "One or more non-price fields differ between raw and adjusted data."
    )

    # --------------------------------------------------------
    # 8. PRICE ADJUSTMENT CONSISTENCY WITHIN EACH ROW
    # --------------------------------------------------------

    section("8. PRICE ADJUSTMENT CONSISTENCY")

    available_price_pairs = [
        c for c in ratio_columns
        if f"{c}_raw" in merged.columns
        and f"{c}_adjusted" in merged.columns
    ]

    row_ratio_errors = {}

    for col in available_price_pairs:
        a = pd.to_numeric(merged[f"{col}_raw"], errors="coerce")
        b = pd.to_numeric(merged[f"{col}_adjusted"], errors="coerce")

        valid = a.notna() & b.notna() & (a != 0) & (b != 0)

        ratio = a[valid] / b[valid]

        if "Close" in ratio_columns:
            close_a = pd.to_numeric(merged["Close_raw"], errors="coerce")
            close_b = pd.to_numeric(merged["Close_adjusted"], errors="coerce")
            close_valid = (
                close_a.notna() & close_b.notna()
                & (close_a != 0) & (close_b != 0)
            )

            common = valid & close_valid
            current_ratio = (
                pd.to_numeric(merged.loc[common, f"{col}_raw"], errors="coerce")
                / pd.to_numeric(merged.loc[common, f"{col}_adjusted"], errors="coerce")
            )
            close_ratio = close_a[common] / close_b[common]

            error = (current_ratio - close_ratio).abs()
            row_ratio_errors[col] = float(error.max()) if len(error) else np.nan

            log(
                f"{col}: maximum absolute ratio difference vs Close = "
                f"{row_ratio_errors[col]:.12g}"
            )

    # --------------------------------------------------------
    # 9. CORPORATE-ACTION REGISTER
    # --------------------------------------------------------

    section("9. CORPORATE-ACTION REGISTER")

    if events is not None:
        log(f"Register rows: {len(events):,}")
        log(f"Register columns: {events.columns.tolist()}")
        log(f"Missing values by column:\n{events.isna().sum().to_string()}")

        log("\nRegister sample:")
        log(events.head(10).to_string(index=False))

        event_date_cols = [
            c for c in events.columns
            if "date" in c.lower()
        ]

        for col in event_date_cols:
            parsed = pd.to_datetime(events[col], errors="coerce")
            log(
                f"{col}: valid dates={parsed.notna().sum():,}, "
                f"invalid dates={parsed.isna().sum():,}"
            )
    else:
        warnings.append(
            "Corporate-action register was not available for inspection."
        )

    # --------------------------------------------------------
    # 10. DAILY RETURN DISCONTINUITY SCREEN
    # --------------------------------------------------------

    section("10. ADJUSTED PRICE DISCONTINUITY SCREEN")

    adjusted_sorted = adjusted.sort_values(
        ["Symbol", "Date"]
    ).copy()

    adjusted_sorted["Close"] = pd.to_numeric(
        adjusted_sorted["Close"], errors="coerce"
    )

    adjusted_sorted["Daily_Return"] = (
        adjusted_sorted.groupby("Symbol")["Close"]
        .pct_change(fill_method=None)
    )

    extreme = adjusted_sorted[
        adjusted_sorted["Daily_Return"].abs() >= 0.15
    ].copy()

    log(f"Adjusted daily returns with absolute magnitude >= 15%: {len(extreme):,}")

    if len(extreme):
        extreme["Abs_Return"] = extreme["Daily_Return"].abs()

        log("\nLargest adjusted daily movements:")
        cols = [
            "Date", "Symbol", "Close",
            "Daily_Return", "Abs_Return"
        ]
        log(
            extreme.nlargest(30, "Abs_Return")[cols]
            .to_string(index=False)
        )

    # --------------------------------------------------------
    # 11. HISTORICAL COVERAGE
    # --------------------------------------------------------

    section("11. HISTORICAL COVERAGE")

    coverage = (
        adjusted_sorted.groupby("Symbol")
        .agg(
            Observations=("Date", "count"),
            First_Date=("Date", "min"),
            Last_Date=("Date", "max"),
        )
        .sort_values("Observations")
    )

    log(coverage.to_string())

    # --------------------------------------------------------
    # 12. FINAL SUMMARY
    # --------------------------------------------------------

    section("12. FINAL AUDIT SUMMARY")

    log(f"Total blocking issues: {len(issues)}")
    log(f"Warnings: {len(warnings)}")

    for item in issues:
        log("[BLOCKER] " + item)

    for item in warnings:
        log("[WARNING] " + item)

    if issues:
        log("\nDATA FOUNDATION STATUS: NOT CLEARED")
        log("Resolve the listed blockers before downstream analysis.")
    else:
        log("\nDATA FOUNDATION STATUS: STRUCTURAL CHECKS PASSED")
        log(
            "This does not independently certify corporate-action "
            "completeness or economic total-return accuracy."
        )

except Exception as exc:
    log("\nAUDIT EXECUTION ERROR")
    log(str(exc))
    log(traceback.format_exc())
    issues.append(str(exc))

finally:
    REPORT_FILE.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )

    print("\n" + "=" * 75)
    print("AUDIT REPORT SAVED")
    print(REPORT_FILE)
    print("=" * 75)
