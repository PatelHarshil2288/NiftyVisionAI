
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

STOCK_DIR = ROOT / "data" / "raw" / "recovered_nse"
BENCHMARK_DIR = ROOT / "data" / "raw" / "benchmark"

OUTPUT_DIR = (
    ROOT
    / "data"
    / "processed"
    / "recovered_nse_audit"
    / "trading_calendar_coverage"
)

PR_FILES = sorted(
    BENCHMARK_DIR.glob("NIFTY 50_Historical_PR_*.csv")
)

if OUTPUT_DIR.exists():
    raise FileExistsError(
        f"Output folder already exists: {OUTPUT_DIR}. "
        "This script will not overwrite previous reports."
    )

if len(PR_FILES) != 11:
    raise RuntimeError(
        f"Expected 11 NIFTY PR files; found {len(PR_FILES)}."
    )


# ---------------------------------------------------------
# 1. Build NIFTY 50 benchmark trading calendar
# ---------------------------------------------------------

benchmark_dates = set()
benchmark_file_results = []

for path in PR_FILES:
    df = pd.read_csv(path)

    if "Date" not in df.columns:
        raise ValueError(f"Date column missing: {path.name}")

    parsed_dates = pd.to_datetime(
        df["Date"].astype(str).str.strip(),
        format="%d %b %Y",
        errors="coerce",
    )

    invalid_count = int(parsed_dates.isna().sum())

    if invalid_count:
        raise ValueError(
            f"{invalid_count} invalid dates in {path.name}"
        )

    dates = set(parsed_dates.dt.normalize())

    benchmark_dates.update(dates)

    benchmark_file_results.append({
        "file": path.name,
        "rows": len(df),
        "unique_dates": len(dates),
        "date_min": min(dates).strftime("%Y-%m-%d"),
        "date_max": max(dates).strftime("%Y-%m-%d"),
    })

benchmark_dates = sorted(benchmark_dates)

if not benchmark_dates:
    raise RuntimeError("No benchmark trading dates found.")


# ---------------------------------------------------------
# 2. Inspect each recovered company
# ---------------------------------------------------------

company_summaries = []
gap_results = []
file_results = []

for company_dir in sorted(STOCK_DIR.iterdir()):
    if not company_dir.is_dir():
        continue

    company = company_dir.name
    company_dates = set()
    company_files = sorted(company_dir.glob("*.csv"))

    for path in company_files:
        try:
            df = pd.read_csv(path, dtype=str)
        except pd.errors.EmptyDataError:
            file_results.append({
                "company": company,
                "file": path.name,
                "status": "EMPTY_FILE",
                "rows": 0,
                "unique_dates": 0,
            })
            continue

        df.columns = [str(c).strip() for c in df.columns]

        if df.empty:
            file_results.append({
                "company": company,
                "file": path.name,
                "status": "EMPTY_DATA",
                "rows": 0,
                "unique_dates": 0,
            })
            continue

        if "Date" not in df.columns:
            raise ValueError(
                f"Date column missing in {path}"
            )

        parsed_dates = pd.to_datetime(
            df["Date"].astype(str).str.strip(),
            format="%d-%b-%Y",
            errors="coerce",
        )

        invalid_count = int(parsed_dates.isna().sum())

        if invalid_count:
            raise ValueError(
                f"{invalid_count} invalid dates in {path}"
            )

        dates = set(parsed_dates.dt.normalize())
        company_dates.update(dates)

        file_results.append({
            "company": company,
            "file": path.name,
            "status": "OK",
            "rows": len(df),
            "unique_dates": len(dates),
        })

    if not company_dates:
        company_summaries.append({
            "company": company,
            "observed_sessions": 0,
            "expected_sessions_in_observed_range": 0,
            "missing_sessions": 0,
            "coverage_pct": None,
            "date_min": None,
            "date_max": None,
            "status": "NO_PRICE_DATA",
        })
        continue

    first_date = min(company_dates)
    last_date = max(company_dates)

    expected_dates = [
        date for date in benchmark_dates
        if first_date <= date <= last_date
    ]

    missing_dates = sorted(
        set(expected_dates) - company_dates
    )

    coverage_pct = (
        100 * (len(expected_dates) - len(missing_dates))
        / len(expected_dates)
        if expected_dates else None
    )

    company_summaries.append({
        "company": company,
        "observed_sessions": len(company_dates),
        "expected_sessions_in_observed_range": len(expected_dates),
        "missing_sessions": len(missing_dates),
        "coverage_pct": round(coverage_pct, 3)
        if coverage_pct is not None else None,
        "date_min": first_date.strftime("%Y-%m-%d"),
        "date_max": last_date.strftime("%Y-%m-%d"),
        "status": "REVIEW" if missing_dates else "COMPLETE",
    })

    # Group consecutive missing benchmark sessions.
    missing_set = set(missing_dates)
    current_group = []

    for date in expected_dates:
        if date in missing_set:
            current_group.append(date)
        elif current_group:
            gap_results.append({
                "company": company,
                "missing_sessions": len(current_group),
                "first_missing_date": (
                    current_group[0].strftime("%Y-%m-%d")
                ),
                "last_missing_date": (
                    current_group[-1].strftime("%Y-%m-%d")
                ),
                "previous_observed_date": (
                    expected_dates[
                        expected_dates.index(current_group[0]) - 1
                    ].strftime("%Y-%m-%d")
                    if expected_dates.index(current_group[0]) > 0
                    else None
                ),
                "next_observed_date": date.strftime("%Y-%m-%d"),
            })
            current_group = []

    if current_group:
        gap_results.append({
            "company": company,
            "missing_sessions": len(current_group),
            "first_missing_date": (
                current_group[0].strftime("%Y-%m-%d")
            ),
            "last_missing_date": (
                current_group[-1].strftime("%Y-%m-%d")
            ),
            "previous_observed_date": (
                expected_dates[
                    expected_dates.index(current_group[0]) - 1
                ].strftime("%Y-%m-%d")
                if expected_dates.index(current_group[0]) > 0
                else None
            ),
            "next_observed_date": None,
        })


# ---------------------------------------------------------
# 3. Save separate reports
# ---------------------------------------------------------

OUTPUT_DIR.mkdir(parents=True, exist_ok=False)

pd.DataFrame(benchmark_file_results).to_csv(
    OUTPUT_DIR / "benchmark_calendar_audit.csv",
    index=False,
)

pd.DataFrame(file_results).to_csv(
    OUTPUT_DIR / "company_file_coverage.csv",
    index=False,
)

pd.DataFrame(company_summaries).to_csv(
    OUTPUT_DIR / "company_calendar_coverage.csv",
    index=False,
)

pd.DataFrame(gap_results).to_csv(
    OUTPUT_DIR / "missing_trading_session_gaps.csv",
    index=False,
)

print("\nTRADING-CALENDAR COVERAGE AUDIT COMPLETED")
print(f"Benchmark PR files: {len(PR_FILES)}")
print(f"Unique benchmark sessions: {len(benchmark_dates)}")
print(f"Benchmark start: {benchmark_dates[0].date()}")
print(f"Benchmark end: {benchmark_dates[-1].date()}")
print(f"Companies inspected: {len(company_summaries)}")
print(
    "Companies with missing sessions:",
    sum(
        row["missing_sessions"] > 0
        for row in company_summaries
    ),
)
print(f"Missing-session gap groups: {len(gap_results)}")
print(f"\nReports saved to: {OUTPUT_DIR}")

