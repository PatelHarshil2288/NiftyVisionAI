
from __future__ import annotations

import csv
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path


# ============================================================
# 1. PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

EQ_SOURCE_DIR = ROOT / "data" / "raw" / "recovered_nse" / "RCOM"

BE_SOURCE_FILE = (
    ROOT
    / "data"
    / "processed"
    / "recovered_nse_audit"
    / "rcom_bhavcopy_full_recovery"
    / "rcom_recovered_records.csv"
)

OUTPUT_DIR = (
    ROOT
    / "data"
    / "processed"
    / "recovered_nse_audit"
    / "rcom_combined"
)


# ============================================================
# 2. STANDARD OUTPUT SCHEMA
# ============================================================

OUTPUT_COLUMNS = [
    "Date",
    "Symbol",
    "Series",
    "Prev Close",
    "Open",
    "High",
    "Low",
    "Last",
    "Close",
    "VWAP",
    "Volume",
    "Turnover",
    "Trades",
    "Deliverable Volume",
    "%Deliverble",
    "Source_Type",
    "Source_File",
    "Record_Status",
]

DUPLICATE_COLUMNS = [
    "Date",
    "Symbol",
    "Series",
    "Source_Type",
    "Source_File",
    "Duplicate_Type",
    "Duplicate_Group_Size",
    "Details",
]

CONFLICT_COLUMNS = [
    "Date",
    "Symbol",
    "Series",
    "Source_Type",
    "Source_File",
    "Conflict_Type",
    "Details",
]


# ============================================================
# 3. GENERAL HELPERS
# ============================================================

def clean(value: object) -> str:
    if value is None:
        return ""

    return str(value).strip()


def parse_date(value: str, date_format: str) -> str:
    return datetime.strptime(
        clean(value),
        date_format,
    ).strftime("%Y-%m-%d")


def write_csv(
    path: Path,
    rows: list[dict],
    columns: list[str],
) -> None:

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
            fieldnames=columns,
            extrasaction="ignore",
        )

        writer.writeheader()
        writer.writerows(rows)


# ============================================================
# 4. LOAD ORIGINAL NSE EQ FILES
# ============================================================

def load_eq_records() -> list[dict]:

    if not EQ_SOURCE_DIR.exists():
        raise FileNotFoundError(EQ_SOURCE_DIR)

    files = sorted(
        EQ_SOURCE_DIR.glob("*.csv")
    )

    if len(files) != 3:
        raise ValueError(
            f"Expected 3 RCOM EQ files, found {len(files)}"
        )

    records = []

    for file_path in files:

        print(f"Reading EQ source: {file_path.name}")

        with file_path.open(
            "r",
            newline="",
            encoding="utf-8-sig",
        ) as file:

            reader = csv.DictReader(file)

            if not reader.fieldnames:
                raise ValueError(
                    f"Missing CSV header: {file_path}"
                )

            # NSE source headers contain trailing spaces.
            # Normalize header names for reliable access.
            header_map = {
                clean(name): name
                for name in reader.fieldnames
            }

            required = {
                "Symbol",
                "Series",
                "Date",
                "Close Price",
            }

            if not required.issubset(header_map):
                raise ValueError(
                    f"Unexpected EQ columns in {file_path.name}: "
                    f"{reader.fieldnames}"
                )

            for raw in reader:

                symbol = clean(
                    raw[header_map["Symbol"]]
                ).upper()

                series = clean(
                    raw[header_map["Series"]]
                ).upper()

                if symbol != "RCOM":
                    continue

                if series != "EQ":
                    raise ValueError(
                        f"Unexpected series in EQ source: "
                        f"{series}, file={file_path.name}"
                    )

                record = {
                    "Date": parse_date(
                        raw[header_map["Date"]],
                        "%d-%b-%Y",
                    ),
                    "Symbol": symbol,
                    "Series": series,
                    "Prev Close": clean(
                        raw.get(header_map.get("Prev Close", ""), "")
                    ),
                    "Open": clean(
                        raw.get(header_map.get("Open Price", ""), "")
                    ),
                    "High": clean(
                        raw.get(header_map.get("High Price", ""), "")
                    ),
                    "Low": clean(
                        raw.get(header_map.get("Low Price", ""), "")
                    ),
                    "Last": clean(
                        raw.get(header_map.get("Last Price", ""), "")
                    ),
                    "Close": clean(
                        raw.get(header_map.get("Close Price", ""), "")
                    ),
                    "VWAP": clean(
                        raw.get(header_map.get("Average Price", ""), "")
                    ),
                    "Volume": clean(
                        raw.get(
                            header_map.get(
                                "Total Traded Quantity", ""
                            ),
                            "",
                        )
                    ),
                    "Turnover": clean(
                        raw.get(
                            header_map.get("Turnover ₹", ""),
                            "",
                        )
                    ),
                    "Trades": clean(
                        raw.get(
                            header_map.get("No. of Trades", ""),
                            "",
                        )
                    ),
                    "Deliverable Volume": clean(
                        raw.get(
                            header_map.get("Deliverable Qty", ""),
                            "",
                        )
                    ),
                    "%Deliverble": clean(
                        raw.get(
                            header_map.get(
                                "% Dly Qt to Traded Qty", ""
                            ),
                            "",
                        )
                    ),
                    "Source_Type": "NSE_SECURITY_ARCHIVE",
                    "Source_File": file_path.name,
                    "Record_Status": "",
                }

                records.append(record)

    return records


# ============================================================
# 5. LOAD RECOVERED NSE BE RECORDS
# ============================================================

def load_be_records() -> list[dict]:

    if not BE_SOURCE_FILE.exists():
        raise FileNotFoundError(BE_SOURCE_FILE)

    records = []

    print("Reading recovered BE source...")

    with BE_SOURCE_FILE.open(
        "r",
        newline="",
        encoding="utf-8-sig",
    ) as file:

        reader = csv.DictReader(file)

        required = {
            "recovery_date",
            "recovery_symbol",
            "recovery_series",
            "CLOSE_PRICE",
            "NET_TRDQTY",
            "record_validation",
        }

        if not reader.fieldnames or not required.issubset(
            set(reader.fieldnames)
        ):
            raise ValueError(
                f"Unexpected BE source columns: {reader.fieldnames}"
            )

        for raw in reader:

            if clean(raw["recovery_symbol"]).upper() != "RCOM":
                continue

            if clean(raw["recovery_series"]).upper() != "BE":
                raise ValueError(
                    "Unexpected series in recovered BE source"
                )

            if clean(raw["record_validation"]).upper() != "VALID":
                raise ValueError(
                    f"Invalid BE source record: {raw}"
                )

            record = {
                "Date": parse_date(
                    raw["recovery_date"],
                    "%Y-%m-%d",
                ),
                "Symbol": "RCOM",
                "Series": "BE",
                "Prev Close": clean(raw.get("PREV_CL_PR")),
                "Open": clean(raw.get("OPEN_PRICE")),
                "High": clean(raw.get("HIGH_PRICE")),
                "Low": clean(raw.get("LOW_PRICE")),
                "Last": "",
                "Close": clean(raw.get("CLOSE_PRICE")),
                "VWAP": "",
                "Volume": clean(raw.get("NET_TRDQTY")),
                "Turnover": clean(raw.get("NET_TRDVAL")),
                "Trades": clean(raw.get("TRADES")),
                "Deliverable Volume": "",
                "%Deliverble": "",
                "Source_Type": "NSE_DAILY_BHAVCOPY",
                "Source_File": "rcom_recovered_records.csv",
                "Record_Status": "",
            }

            records.append(record)

    return records


# ============================================================
# 6. VALIDATE RECORD VALUES
# ============================================================

def validate_record(record: dict) -> list[str]:

    errors = []

    if record["Symbol"] != "RCOM":
        errors.append("WRONG_SYMBOL")

    if record["Series"] not in {"EQ", "BE"}:
        errors.append("UNEXPECTED_SERIES")

    try:
        datetime.strptime(record["Date"], "%Y-%m-%d")
    except ValueError:
        errors.append("INVALID_DATE")

    try:
        close = float(record["Close"].replace(",", ""))

        if close <= 0:
            errors.append("NON_POSITIVE_CLOSE")

    except (ValueError, AttributeError):
        errors.append("INVALID_CLOSE")

    try:
        volume = float(record["Volume"].replace(",", ""))

        if volume < 0:
            errors.append("NEGATIVE_VOLUME")

    except (ValueError, AttributeError):
        errors.append("INVALID_VOLUME")

    return errors


# ============================================================
# 7. DEDUPLICATION AND CONFLICT DETECTION
# ============================================================

def process_duplicates(
    records: list[dict],
) -> tuple[list[dict], list[dict], list[dict]]:

    groups = defaultdict(list)

    for record in records:

        key = (
            record["Date"],
            record["Symbol"],
            record["Series"],
        )

        groups[key].append(record)

    final_records = []
    duplicate_audit = []
    conflict_audit = []

    for key, group in sorted(groups.items()):

        date, symbol, series = key

        # Compare actual market fields, not provenance fields.
        comparison_fields = [
            "Prev Close",
            "Open",
            "High",
            "Low",
            "Last",
            "Close",
            "VWAP",
            "Volume",
            "Turnover",
            "Trades",
            "Deliverable Volume",
            "%Deliverble",
        ]

        signatures = {
            tuple(clean(row[field]) for field in comparison_fields)
            for row in group
        }

        if len(group) == 1:

            final_records.append(group[0])
            continue

        if len(signatures) == 1:

            # Exact duplicate observations:
            # retain one derived record only.
            retained = group[0].copy()
            retained["Record_Status"] = "EXACT_DUPLICATES_COLLAPSED"

            final_records.append(retained)

            for duplicate in group[1:]:

                duplicate_audit.append({
                    "Date": date,
                    "Symbol": symbol,
                    "Series": series,
                    "Source_Type": duplicate["Source_Type"],
                    "Source_File": duplicate["Source_File"],
                    "Duplicate_Type": "EXACT_DUPLICATE",
                    "Duplicate_Group_Size": len(group),
                    "Details": (
                        "All standardized market fields match. "
                        "One derived observation retained."
                    ),
                })

        else:

            # Conflicting records are not silently discarded.
            conflict_sources = sorted({
                row["Source_File"]
                for row in group
            })

            for row in group:

                retained = row.copy()
                retained["Record_Status"] = "CONFLICTING_KEY"

                final_records.append(retained)

                conflict_audit.append({
                    "Date": date,
                    "Symbol": symbol,
                    "Series": series,
                    "Source_Type": row["Source_Type"],
                    "Source_File": row["Source_File"],
                    "Conflict_Type": "SAME_KEY_DIFFERENT_VALUES",
                    "Details": (
                        "Multiple records exist for the same "
                        "date/symbol/series with different market "
                        f"fields. Sources: {conflict_sources}"
                    ),
                })

    final_records.sort(
        key=lambda row: (
            row["Date"],
            row["Symbol"],
            row["Series"],
        )
    )

    return final_records, duplicate_audit, conflict_audit


# ============================================================
# 8. CHECK EQ/BE DATE OVERLAPS
# ============================================================

def detect_cross_series_dates(
    records: list[dict],
) -> list[dict]:

    by_date = defaultdict(set)

    for record in records:
        by_date[record["Date"]].add(record["Series"])

    overlaps = []

    for date, series_set in sorted(by_date.items()):

        if len(series_set) > 1:

            overlaps.append({
                "Date": date,
                "Symbol": "RCOM",
                "Series_Found": "|".join(sorted(series_set)),
                "Review_Status": "REVIEW_REQUIRED",
                "Details": (
                    "Both EQ and BE observations exist on the "
                    "same date. Preserve both until official "
                    "series treatment is verified."
                ),
            })

    return overlaps


# ============================================================
# 9. MAIN
# ============================================================

def main() -> None:

    print("=" * 65)
    print("RCOM HISTORICAL DATASET BUILDER")
    print("=" * 65)

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            "Output directory already exists. "
            "Refusing to overwrite:\n"
            f"{OUTPUT_DIR}"
        )

    print("\nLoading original EQ observations...")

    eq_records = load_eq_records()

    print(f"EQ records loaded: {len(eq_records)}")

    print("\nLoading recovered BE observations...")

    be_records = load_be_records()

    print(f"BE records loaded: {len(be_records)}")

    all_records = eq_records + be_records

    print(f"\nTotal input observations: {len(all_records)}")

    # --------------------------------------------------------
    # Validate input records
    # --------------------------------------------------------

    invalid_records = []

    for record in all_records:

        errors = validate_record(record)

        if errors:

            invalid = record.copy()
            invalid["Record_Status"] = "|".join(errors)

            invalid_records.append(invalid)

    if invalid_records:
        print(
            f"WARNING: {len(invalid_records)} invalid "
            "records detected."
        )

    # --------------------------------------------------------
    # Deduplicate and detect conflicts
    # --------------------------------------------------------

    final_records, duplicate_audit, conflict_audit = (
        process_duplicates(all_records)
    )

    cross_series_overlaps = detect_cross_series_dates(
        final_records
    )

    # --------------------------------------------------------
    # Create output folder only after source loading succeeds
    # --------------------------------------------------------

    OUTPUT_DIR.mkdir(parents=True)

    # --------------------------------------------------------
    # Write combined dataset
    # --------------------------------------------------------

    write_csv(
        OUTPUT_DIR / "rcom_historical_combined.csv",
        final_records,
        OUTPUT_COLUMNS,
    )

    # --------------------------------------------------------
    # Write duplicate audit
    # --------------------------------------------------------

    write_csv(
        OUTPUT_DIR / "rcom_duplicate_audit.csv",
        duplicate_audit,
        DUPLICATE_COLUMNS,
    )

    # --------------------------------------------------------
    # Write conflict audit
    # --------------------------------------------------------

    write_csv(
        OUTPUT_DIR / "rcom_conflict_audit.csv",
        conflict_audit,
        CONFLICT_COLUMNS,
    )

    # --------------------------------------------------------
    # Write cross-series overlap report
    # --------------------------------------------------------

    overlap_columns = [
        "Date",
        "Symbol",
        "Series_Found",
        "Review_Status",
        "Details",
    ]

    write_csv(
        OUTPUT_DIR / "rcom_cross_series_overlap_audit.csv",
        cross_series_overlaps,
        overlap_columns,
    )

    # --------------------------------------------------------
    # Write invalid-record report
    # --------------------------------------------------------

    invalid_columns = OUTPUT_COLUMNS

    write_csv(
        OUTPUT_DIR / "rcom_invalid_records.csv",
        invalid_records,
        invalid_columns,
    )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    series_counts = Counter(
        row["Series"]
        for row in final_records
    )

    status_counts = Counter(
        row["Record_Status"] or "STANDARD"
        for row in final_records
    )

    dates = sorted({
        row["Date"]
        for row in final_records
    })

    summary = [
        {"Metric": "EQ input records", "Value": len(eq_records)},
        {"Metric": "BE input records", "Value": len(be_records)},
        {"Metric": "Total input records", "Value": len(all_records)},
        {"Metric": "Final output records", "Value": len(final_records)},
        {"Metric": "Unique dates", "Value": len(dates)},
        {"Metric": "Exact duplicate rows removed", "Value": len(duplicate_audit)},
        {"Metric": "Conflicting observations", "Value": len(conflict_audit)},
        {"Metric": "Invalid input records", "Value": len(invalid_records)},
        {"Metric": "EQ output records", "Value": series_counts.get("EQ", 0)},
        {"Metric": "BE output records", "Value": series_counts.get("BE", 0)},
        {"Metric": "Cross-series overlapping dates", "Value": len(cross_series_overlaps)},
        {"Metric": "Earliest date", "Value": dates[0] if dates else ""},
        {"Metric": "Latest date", "Value": dates[-1] if dates else ""},
    ]

    write_csv(
        OUTPUT_DIR / "rcom_combination_summary.csv",
        summary,
        ["Metric", "Value"],
    )

    # --------------------------------------------------------
    # Final report
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("RCOM DATASET BUILD COMPLETED")
    print("=" * 65)

    print(f"EQ input records: {len(eq_records)}")
    print(f"BE input records: {len(be_records)}")
    print(f"Total input records: {len(all_records)}")
    print(f"Final output records: {len(final_records)}")
    print(f"Unique dates: {len(dates)}")
    print(f"Exact duplicates removed: {len(duplicate_audit)}")
    print(f"Conflicting observations: {len(conflict_audit)}")
    print(f"Invalid input records: {len(invalid_records)}")
    print(f"EQ output records: {series_counts.get('EQ', 0)}")
    print(f"BE output records: {series_counts.get('BE', 0)}")
    print(
        "Cross-series overlapping dates: "
        f"{len(cross_series_overlaps)}"
    )

    print("\nOUTPUT DIRECTORY:")
    print(OUTPUT_DIR)

    print("\nIMPORTANT:")
    print(
        "This is a separate research dataset. "
        "It has NOT been integrated into the NIFTY 50 "
        "adjusted-price dataset."
    )

    print(
        "\nOriginal EQ files and recovered BE records "
        "were not modified."
    )


if __name__ == "__main__":
    main()
