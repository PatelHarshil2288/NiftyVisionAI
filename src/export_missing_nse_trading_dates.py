
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

STOCK_DIR = ROOT / "data" / "raw" / "recovered_nse"
BENCHMARK_DIR = ROOT / "data" / "raw" / "benchmark"

OUTPUT_DIR = (
    ROOT / "data" / "processed"
    / "recovered_nse_audit"
    / "trading_calendar_coverage"
)

OUTPUT_FILE = OUTPUT_DIR / "missing_trading_dates_detail.csv"

if OUTPUT_FILE.exists():
    raise FileExistsError(
        f"Refusing to overwrite existing report: {OUTPUT_FILE}"
    )

# Build benchmark calendar from NIFTY 50 PR files.
benchmark_files = sorted(
    BENCHMARK_DIR.glob("NIFTY 50_Historical_PR_*.csv")
)

if len(benchmark_files) != 11:
    raise RuntimeError(
        f"Expected 11 benchmark files, found {len(benchmark_files)}"
    )

benchmark_dates = set()

for path in benchmark_files:
    df = pd.read_csv(path)

    dates = pd.to_datetime(
        df["Date"].astype(str).str.strip(),
        format="%d %b %Y",
        errors="coerce",
    )

    if dates.isna().any():
        raise ValueError(f"Invalid benchmark dates in {path.name}")

    benchmark_dates.update(dates.dt.normalize())

benchmark_dates = sorted(benchmark_dates)

results = []

for company_dir in sorted(STOCK_DIR.iterdir()):
    if not company_dir.is_dir():
        continue

    company = company_dir.name
    observed_dates = set()

    for path in sorted(company_dir.glob("*.csv")):
        try:
            df = pd.read_csv(path, dtype=str)
        except pd.errors.EmptyDataError:
            continue

        if df.empty:
            continue

        df.columns = [str(c).strip() for c in df.columns]

        dates = pd.to_datetime(
            df["Date"].astype(str).str.strip(),
            format="%d-%b-%Y",
            errors="coerce",
        )

        if dates.isna().any():
            raise ValueError(f"Invalid stock dates in {path}")

        observed_dates.update(dates.dt.normalize())

    if not observed_dates:
        continue

    first_date = min(observed_dates)
    last_date = max(observed_dates)

    expected_dates = [
        date for date in benchmark_dates
        if first_date <= date <= last_date
    ]

    missing_dates = sorted(
        set(expected_dates) - observed_dates
    )

    for date in missing_dates:
        results.append({
            "company": company,
            "missing_date": date.strftime("%Y-%m-%d"),
            "observed_first_date": first_date.strftime("%Y-%m-%d"),
            "observed_last_date": last_date.strftime("%Y-%m-%d"),
            "recovery_status": "NOT_RECOVERED",
            "review_note": "Verify against NSE security-wise archive",
        })

report = pd.DataFrame(results)

if report.empty:
    raise RuntimeError("No missing dates found.")

report = report.sort_values(
    ["company", "missing_date"]
).reset_index(drop=True)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
report.to_csv(OUTPUT_FILE, index=False)

print("\nMISSING TRADING DATE REPORT CREATED")
print(f"Missing date records: {len(report)}")
print("\nRecords by company:")
print(report.groupby("company").size().to_string())
print(f"\nSaved to: {OUTPUT_FILE}")
