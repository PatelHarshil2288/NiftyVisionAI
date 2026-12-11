
from __future__ import annotations

import csv
import io
import time
import urllib.request
import zipfile

from collections import Counter
from datetime import datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path


# ============================================================
# 1. PROJECT PATHS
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

OUTPUT_DIR = (
    ROOT
    / "data"
    / "processed"
    / "recovered_nse_audit"
    / "rcom_bhavcopy_full_recovery"
)


# ============================================================
# 2. DOWNLOAD CONFIGURATION
# ============================================================

USER_AGENT = "Mozilla/5.0"
REFERER = "https://www.nseindia.com/all-reports"

DOWNLOAD_TIMEOUT = 30
MAX_RETRIES = 3

RETRY_DELAY_SECONDS = 3
REQUEST_DELAY_SECONDS = 1.0

ALLOWED_SERIES = {"EQ", "BE"}

REQUIRED_COLUMNS = {
    "SYMBOL",
    "SERIES",
    "CLOSE_PRICE",
    "NET_TRDQTY",
}


# ============================================================
# 3. GENERAL HELPERS
# ============================================================

def parse_positive_decimal(value: str) -> Decimal | None:
    """Parse a positive numeric value safely."""

    try:
        cleaned = str(value).strip().replace(",", "")
        number = Decimal(cleaned)

        if not number.is_finite() or number <= 0:
            return None

        return number

    except (InvalidOperation, ValueError):
        return None


def write_csv(
    path: Path,
    rows: list[dict],
    fieldnames: list[str],
) -> None:
    """Write CSV without overwriting an existing file."""

    if path.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing file: {path}"
        )

    with path.open(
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
        writer.writerows(rows)


# ============================================================
# 4. READ MISSING-DATE CHECKLIST
# ============================================================

def load_rcom_missing_dates() -> list[datetime]:

    if not MISSING_FILE.exists():
        raise FileNotFoundError(MISSING_FILE)

    with MISSING_FILE.open(
        "r",
        newline="",
        encoding="utf-8-sig",
    ) as file:

        reader = csv.DictReader(file)

        required = {
            "company",
            "missing_date",
            "recovery_status",
        }

        if not reader.fieldnames or not required.issubset(
            set(reader.fieldnames)
        ):
            raise ValueError(
                f"Unexpected missing-date report columns: "
                f"{reader.fieldnames}"
            )

        rows = list(reader)

    rcom_dates = []

    for row in rows:

        company = row["company"].strip().upper()

        if company != "RCOM":
            continue

        # Only process dates not already recovered.
        status = row["recovery_status"].strip().upper()

        if status != "NOT_RECOVERED":
            continue

        date = datetime.strptime(
            row["missing_date"].strip(),
            "%Y-%m-%d",
        )

        rcom_dates.append(date)

    rcom_dates.sort()

    # Prevent accidental repeated downloads.
    unique_dates = sorted(set(rcom_dates))

    if len(unique_dates) != len(rcom_dates):
        raise ValueError(
            "Duplicate RCOM dates found in the missing-date report"
        )

    return unique_dates


# ============================================================
# 5. DOWNLOAD NSE BHAVCOPY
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

    for attempt in range(1, MAX_RETRIES + 1):

        try:

            with urllib.request.urlopen(
                request,
                timeout=DOWNLOAD_TIMEOUT,
            ) as response:

                zip_bytes = response.read()

            if not zipfile.is_zipfile(
                io.BytesIO(zip_bytes)
            ):
                raise ValueError(
                    "NSE response is not a valid ZIP archive"
                )

            with zipfile.ZipFile(
                io.BytesIO(zip_bytes)
            ) as archive:

                bad_file = archive.testzip()

                if bad_file is not None:
                    raise ValueError(
                        f"ZIP integrity failure: {bad_file}"
                    )

            return zip_bytes

        except Exception as exc:

            last_error = exc

            print(
                f"    Attempt {attempt}/{MAX_RETRIES} failed: "
                f"{exc}"
            )

            if attempt < MAX_RETRIES:
                time.sleep(RETRY_DELAY_SECONDS)

    raise RuntimeError(
        f"Download failed after {MAX_RETRIES} attempts: "
        f"{last_error}"
    )


# ============================================================
# 6. EXTRACT RCOM RECORDS
# ============================================================

def extract_rcom_records(
    zip_bytes: bytes,
    date: datetime,
) -> list[dict]:

    date_code = date.strftime("%d%m%y")

    expected_csv = f"Pd{date_code}.csv"

    with zipfile.ZipFile(
        io.BytesIO(zip_bytes)
    ) as archive:

        names = archive.namelist()

        if expected_csv not in names:
            raise ValueError(
                f"Expected {expected_csv} not found in archive"
            )

        content = archive.read(
            expected_csv
        ).decode(
            "utf-8-sig",
            errors="replace",
        )

    reader = csv.DictReader(
        io.StringIO(content)
    )

    if not reader.fieldnames:
        raise ValueError("Bhavcopy CSV header is missing")

    if not REQUIRED_COLUMNS.issubset(
        set(reader.fieldnames)
    ):
        raise ValueError(
            f"Unexpected NSE columns: {reader.fieldnames}"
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

        close_price = parse_positive_decimal(
            row.get("CLOSE_PRICE", "")
        )

        traded_quantity = parse_positive_decimal(
            row.get("NET_TRDQTY", "")
        )

        validation_errors = []

        if close_price is None:
            validation_errors.append(
                "INVALID_CLOSE_PRICE"
            )

        if traded_quantity is None:
            validation_errors.append(
                "INVALID_TRADED_QUANTITY"
            )

        record = {
            "recovery_date": date.strftime("%Y-%m-%d"),
            "recovery_symbol": symbol,
            "recovery_series": series,
            **{
                key: (value or "").strip()
                for key, value in row.items()
            },
            "record_validation": (
                "VALID"
                if not validation_errors
                else "|".join(validation_errors)
            ),
        }

        records.append(record)

    return records


# ============================================================
# 7. PROCESS ONE DATE
# ============================================================

def process_date(
    date: datetime,
    output_dir: Path,
) -> tuple[list[dict], dict]:

    date_code = date.strftime("%d%m%y")
    date_text = date.strftime("%Y-%m-%d")

    print(f"\nChecking {date_text} ...")

    audit = {
        "recovery_date": date_text,
        "symbol": "RCOM",
        "download_status": "",
        "recovery_status": "",
        "records_found": 0,
        "valid_records": 0,
        "invalid_records": 0,
        "series_found": "",
        "archive_name": "",
        "error": "",
    }

    try:

        zip_bytes = download_bhavcopy(date)

        archive_name = f"NSE_PR_{date_code}.zip"
        archive_path = output_dir / archive_name

        # Preserve the official downloaded archive.
        if archive_path.exists():
            raise FileExistsError(archive_path)

        archive_path.write_bytes(zip_bytes)

        audit["download_status"] = "SUCCESS"
        audit["archive_name"] = archive_name

        records = extract_rcom_records(
            zip_bytes,
            date,
        )

        audit["records_found"] = len(records)

        if not records:

            audit["recovery_status"] = "NO_RCOM_ROW"

            print("    NO_RCOM_ROW")

            return [], audit

        valid_records = [
            row
            for row in records
            if row["record_validation"] == "VALID"
        ]

        invalid_records = [
            row
            for row in records
            if row["record_validation"] != "VALID"
        ]

        audit["valid_records"] = len(valid_records)
        audit["invalid_records"] = len(invalid_records)

        series_found = sorted({
            row["recovery_series"]
            for row in records
        })

        audit["series_found"] = "|".join(series_found)

        # Check duplicate symbol/series/date combinations.
        keys = [
            (
                row["recovery_date"],
                row["recovery_symbol"],
                row["recovery_series"],
            )
            for row in records
        ]

        duplicate_count = (
            len(keys) - len(set(keys))
        )

        if duplicate_count > 0:

            audit["recovery_status"] = "DUPLICATE_RECORDS"

        elif invalid_records:

            audit["recovery_status"] = "INVALID_RCOM_ROW"

        else:

            audit["recovery_status"] = "RECOVERED"

        print(
            f"    Records: {len(records)} | "
            f"Valid: {len(valid_records)} | "
            f"Series: {', '.join(series_found)} | "
            f"Status: {audit['recovery_status']}"
        )

        return records, audit

    except Exception as exc:

        audit["download_status"] = "FAILED"
        audit["recovery_status"] = "DOWNLOAD_ERROR"
        audit["error"] = str(exc)

        print(f"    ERROR: {exc}")

        return [], audit


# ============================================================
# 8. MAIN
# ============================================================

def main() -> None:

    print("=" * 65)
    print("RCOM — FULL NSE BHAVCOPY RECOVERY")
    print("=" * 65)

    # Never overwrite existing output.
    if OUTPUT_DIR.exists():
        raise FileExistsError(
            "Output directory already exists. "
            "Rename it or choose a new output directory before "
            "running again:\n"
            f"{OUTPUT_DIR}"
        )

    missing_dates = load_rcom_missing_dates()

    if not missing_dates:
        raise ValueError(
            "No RCOM dates marked NOT_RECOVERED were found."
        )

    print(f"\nMissing RCOM dates: {len(missing_dates)}")
    print(f"First date: {missing_dates[0]:%Y-%m-%d}")
    print(f"Last date: {missing_dates[-1]:%Y-%m-%d}")

    print(
        f"\nMaximum retry attempts per date: {MAX_RETRIES}"
    )

    print(
        f"Delay between requests: "
        f"{REQUEST_DELAY_SECONDS} seconds"
    )

    print("\nCreating separate recovery directory...")

    OUTPUT_DIR.mkdir(parents=True)

    all_records = []
    audit_rows = []

    # --------------------------------------------------------
    # Process all missing dates
    # --------------------------------------------------------

    for index, date in enumerate(
        missing_dates,
        start=1,
    ):

        print(
            f"\n[{index}/{len(missing_dates)}]",
            end=" ",
        )

        records, audit = process_date(
            date,
            OUTPUT_DIR,
        )

        all_records.extend(records)
        audit_rows.append(audit)

        # Respectful delay between NSE requests.
        if index < len(missing_dates):
            time.sleep(REQUEST_DELAY_SECONDS)

    # --------------------------------------------------------
    # Detect duplicates across the complete result
    # --------------------------------------------------------

    record_keys = [
        (
            row["recovery_date"],
            row["recovery_symbol"],
            row["recovery_series"],
        )
        for row in all_records
    ]

    key_counts = Counter(record_keys)

    duplicate_records = [
        row
        for row in all_records
        if key_counts[
            (
                row["recovery_date"],
                row["recovery_symbol"],
                row["recovery_series"],
            )
        ] > 1
    ]

    # --------------------------------------------------------
    # Export recovered records
    # --------------------------------------------------------

    record_columns = sorted({
        key
        for row in all_records
        for key in row
    })

    if not record_columns:
        record_columns = [
            "recovery_date",
            "recovery_symbol",
            "recovery_series",
            "record_validation",
        ]

    write_csv(
        OUTPUT_DIR / "rcom_recovered_records.csv",
        all_records,
        record_columns,
    )

    # --------------------------------------------------------
    # Export date-level audit
    # --------------------------------------------------------

    audit_columns = [
        "recovery_date",
        "symbol",
        "download_status",
        "recovery_status",
        "records_found",
        "valid_records",
        "invalid_records",
        "series_found",
        "archive_name",
        "error",
    ]

    write_csv(
        OUTPUT_DIR / "rcom_recovery_audit.csv",
        audit_rows,
        audit_columns,
    )

    # --------------------------------------------------------
    # Export duplicate report
    # --------------------------------------------------------

    duplicate_columns = [
        "recovery_date",
        "recovery_symbol",
        "recovery_series",
        "CLOSE_PRICE",
        "NET_TRDQTY",
        "record_validation",
    ]

    write_csv(
        OUTPUT_DIR / "rcom_duplicate_records.csv",
        duplicate_records,
        duplicate_columns,
    )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    status_counts = Counter(
        row["recovery_status"]
        for row in audit_rows
    )

    total_valid = sum(
        row["valid_records"]
        for row in audit_rows
    )

    total_invalid = sum(
        row["invalid_records"]
        for row in audit_rows
    )

    downloaded_archives = len(
        list(OUTPUT_DIR.glob("*.zip"))
    )

    print("\n" + "=" * 65)
    print("FULL RECOVERY COMPLETED")
    print("=" * 65)

    print(f"Dates requested: {len(missing_dates)}")
    print(f"Archives downloaded: {downloaded_archives}")
    print(f"Records extracted: {len(all_records)}")
    print(f"Valid records: {total_valid}")
    print(f"Invalid records: {total_invalid}")
    print(f"Duplicate records: {len(duplicate_records)}")

    print("\nDATE-LEVEL STATUS SUMMARY")

    for status, count in sorted(status_counts.items()):
        print(f"{status}: {count}")

    print("\nOUTPUT FILES")

    print(
        OUTPUT_DIR / "rcom_recovered_records.csv"
    )

    print(
        OUTPUT_DIR / "rcom_recovery_audit.csv"
    )

    print(
        OUTPUT_DIR / "rcom_duplicate_records.csv"
    )

    print(
        f"\nPreserved NSE ZIP archives: {downloaded_archives}"
    )

    print(
        "\nOriginal raw data, adjusted prices, "
        "and previous pilot folders were not modified."
    )

    print("\nIMPORTANT:")
    print(
        "Recovered records are not yet approved for integration "
        "into the adjusted-price dataset."
    )


if __name__ == "__main__":
    main()
