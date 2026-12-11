
from __future__ import annotations

import csv
import io
import time
import urllib.request
import zipfile

from datetime import datetime
from pathlib import Path


# ============================================================
# PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

MISSING_FILE = (
    ROOT
    / "data"
    / "processed"
    / "recovered_nse_audit"
    / "trading_calendar_coverage"
    / "missing_trading_dates_detail.csv"
)

# New output folder: original pilot remains untouched.
OUTPUT_DIR = (
    ROOT
    / "data"
    / "processed"
    / "recovered_nse_audit"
    / "rcom_bhavcopy_recovery_pilot_v2"
)


# ============================================================
# CONFIGURATION
# ============================================================

USER_AGENT = "Mozilla/5.0"
REFERER = "https://www.nseindia.com/all-reports"

PILOT_COUNT = 5
DOWNLOAD_TIMEOUT = 30
RETRY_COUNT = 3
RETRY_DELAY_SECONDS = 3

ALLOWED_SERIES = {"EQ", "BE"}


# ============================================================
# DOWNLOAD OFFICIAL NSE BHAVCOPY
# ============================================================

def download_bhavcopy(date: datetime) -> bytes:

    date_code = date.strftime("%d%m%y")

    url = (
        "https://nsearchives.nseindia.com/archives/equities/"
        f"bhavcopy/pr/PR{date_code}.zip"
    )

    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Referer": REFERER,
        },
    )

    last_error = None

    for attempt in range(1, RETRY_COUNT + 1):

        try:

            with urllib.request.urlopen(
                request,
                timeout=DOWNLOAD_TIMEOUT,
            ) as response:

                zip_bytes = response.read()

            # Validate that the response is a readable ZIP.
            with zipfile.ZipFile(io.BytesIO(zip_bytes)) as archive:
                if archive.testzip() is not None:
                    raise ValueError("ZIP integrity test failed")

            return zip_bytes

        except Exception as exc:

            last_error = exc

            print(
                f"  Download attempt {attempt}/{RETRY_COUNT} "
                f"failed: {exc}"
            )

            if attempt < RETRY_COUNT:
                time.sleep(RETRY_DELAY_SECONDS)

    raise RuntimeError(
        f"Could not download NSE Bhavcopy: {last_error}"
    )


# ============================================================
# EXTRACT RCOM RECORDS
# ============================================================

def extract_rcom_records(
    zip_bytes: bytes,
    date: datetime,
) -> list[dict]:

    date_code = date.strftime("%d%m%y")

    expected_csv = f"Pd{date_code}.csv"

    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as archive:

        if expected_csv not in archive.namelist():
            raise ValueError(
                f"Expected file {expected_csv} not found in ZIP"
            )

        content = archive.read(expected_csv).decode(
            "utf-8-sig",
            errors="replace",
        )

    reader = csv.DictReader(io.StringIO(content))

    required_columns = {
        "SYMBOL",
        "SERIES",
        "CLOSE_PRICE",
        "NET_TRDQTY",
    }

    if not reader.fieldnames:
        raise ValueError("CSV header is missing")

    if not required_columns.issubset(set(reader.fieldnames)):
        raise ValueError(
            f"Unexpected CSV columns: {reader.fieldnames}"
        )

    records = []

    for row in reader:

        symbol = (
            row.get("SYMBOL") or ""
        ).strip().upper()

        series = (
            row.get("SERIES") or ""
        ).strip().upper()

        if symbol != "RCOM":
            continue

        if series not in ALLOWED_SERIES:
            continue

        # Preserve original NSE fields.
        # Custom metadata uses distinct names to avoid
        # case-insensitive duplicate-column conflicts.
        record = {
            "recovery_date": date.strftime("%Y-%m-%d"),
            "recovery_symbol": symbol,
            "recovery_series": series,
            **{
                key: (value or "").strip()
                for key, value in row.items()
            },
        }

        records.append(record)

    return records


# ============================================================
# MAIN RECOVERY PROCESS
# ============================================================

def main() -> None:

    print("=" * 60)
    print("RCOM NSE BHAVCOPY RECOVERY — FIVE-DATE PILOT")
    print("=" * 60)

    # --------------------------------------------------------
    # Validate input
    # --------------------------------------------------------

    if not MISSING_FILE.exists():
        raise FileNotFoundError(
            f"Missing-date report not found: {MISSING_FILE}"
        )

    # Never overwrite existing output.
    if OUTPUT_DIR.exists():
        raise FileExistsError(
            "Output directory already exists. "
            "The script will not overwrite existing results:\n"
            f"{OUTPUT_DIR}"
        )

    # --------------------------------------------------------
    # Read missing-date report
    # --------------------------------------------------------

    with MISSING_FILE.open(
        "r",
        newline="",
        encoding="utf-8-sig",
    ) as file:

        missing_rows = list(csv.DictReader(file))

    rcom_rows = [
        row
        for row in missing_rows
        if row["company"].strip().upper() == "RCOM"
    ]

    rcom_rows.sort(
        key=lambda row: row["missing_date"]
    )

    if not rcom_rows:
        raise ValueError(
            "No RCOM missing dates found in the report"
        )

    pilot_rows = rcom_rows[:PILOT_COUNT]

    print(f"\nRCOM missing dates available: {len(rcom_rows)}")
    print(f"Pilot dates selected: {len(pilot_rows)}")

    # --------------------------------------------------------
    # Create new output directory
    # --------------------------------------------------------

    OUTPUT_DIR.mkdir(parents=True)

    results = []

    # --------------------------------------------------------
    # Process each missing date
    # --------------------------------------------------------

    for item in pilot_rows:

        date = datetime.strptime(
            item["missing_date"],
            "%Y-%m-%d",
        )

        date_code = date.strftime("%d%m%y")

        print(f"\nChecking {date:%Y-%m-%d} ...")

        try:

            zip_bytes = download_bhavcopy(date)

            # Preserve original downloaded archive.
            archive_name = f"NSE_PR_{date_code}.zip"

            archive_path = OUTPUT_DIR / archive_name

            archive_path.write_bytes(zip_bytes)

            records = extract_rcom_records(
                zip_bytes,
                date,
            )

            if records:

                for record in records:

                    record["recovery_status"] = "RECOVERED"

                    results.append(record)

                print("  RECOVERED:")

                for record in records:

                    print(
                        f"    Series: {record['recovery_series']} | "
                        f"Close: {record['CLOSE_PRICE']} | "
                        f"Quantity: {record['NET_TRDQTY']}"
                    )

            else:

                results.append({
                    "recovery_date": date.strftime("%Y-%m-%d"),
                    "recovery_symbol": "RCOM",
                    "recovery_series": "",
                    "recovery_status": "NO_RCOM_ROW",
                })

                print("  NO_RCOM_ROW")

        except Exception as exc:

            results.append({
                "recovery_date": date.strftime("%Y-%m-%d"),
                "recovery_symbol": "RCOM",
                "recovery_series": "",
                "recovery_status": "DOWNLOAD_ERROR",
                "error": str(exc),
            })

            print(f"  DOWNLOAD_ERROR: {exc}")

    # --------------------------------------------------------
    # Export results
    # --------------------------------------------------------

    result_file = (
        OUTPUT_DIR / "rcom_bhavcopy_pilot_v2.csv"
    )

    fieldnames = sorted({
        key
        for row in results
        for key in row
    })

    with result_file.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
            extrasaction="ignore",
        )

        writer.writeheader()
        writer.writerows(results)

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    recovered_dates = {
        row["recovery_date"]
        for row in results
        if row["recovery_status"] == "RECOVERED"
    }

    recovered_records = sum(
        row["recovery_status"] == "RECOVERED"
        for row in results
    )

    no_row_dates = sum(
        row["recovery_status"] == "NO_RCOM_ROW"
        for row in results
    )

    failed_dates = sum(
        row["recovery_status"] == "DOWNLOAD_ERROR"
        for row in results
    )

    print("\n" + "=" * 60)
    print("PILOT COMPLETED")
    print("=" * 60)

    print(f"Dates checked: {len(pilot_rows)}")
    print(f"Unique recovered dates: {len(recovered_dates)}")
    print(f"Recovered records: {recovered_records}")
    print(f"Dates with no RCOM row: {no_row_dates}")
    print(f"Download/processing errors: {failed_dates}")
    print(
        f"Downloaded archives: "
        f"{len(list(OUTPUT_DIR.glob('*.zip')))}"
    )

    print(f"\nCSV output: {result_file}")
    print(f"Output directory: {OUTPUT_DIR}")

    print("\nOriginal raw data and previous pilot were not modified.")


if __name__ == "__main__":
    main()
