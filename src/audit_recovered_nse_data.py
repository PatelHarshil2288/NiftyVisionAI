
from pathlib import Path
import csv
import re

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "data" / "raw" / "recovered_nse"
OUTPUT_DIR = (
    ROOT / "data" / "processed" / "recovered_nse_audit"
)

PRICE_COLUMNS = [
    "Prev Close",
    "Open Price",
    "High Price",
    "Low Price",
    "Last Price",
    "Close Price",
    "Average Price",
]

REQUIRED_COLUMNS = [
    "Symbol",
    "Series",
    "Date",
    "Close Price",
]

def clean_number(value):
    """Convert NSE-formatted numeric text into a float."""
    if pd.isna(value):
        return None

    value = str(value).strip()
    if not value:
        return None

    value = value.replace(",", "").replace("₹", "").strip()

    try:
        return float(value)
    except ValueError:
        return None


def inspect_file(path):
    """Read and inspect one CSV without changing the source."""
    result = {
        "file": str(path.relative_to(ROOT)),
        "company_folder": path.parent.name,
        "filename": path.name,
        "status": "OK",
        "rows": 0,
        "unique_dates": 0,
        "duplicate_dates": 0,
        "duplicate_rows": 0,
        "invalid_dates": 0,
        "date_min": None,
        "date_max": None,
        "symbols": "",
        "series": "",
    }

    try:
        df = pd.read_csv(path, dtype=str)
    except pd.errors.EmptyDataError:
        result["status"] = "EMPTY_FILE"
        return result, None
    except Exception as exc:
        result["status"] = f"READ_ERROR: {exc}"
        return result, None

    # Normalize NSE headers, which contain trailing spaces.
    df.columns = [str(c).strip() for c in df.columns]

    result["rows"] = len(df)

    if df.empty:
        result["status"] = "EMPTY_DATA"
        return result, df

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        result["status"] = "MISSING_COLUMNS: " + ", ".join(missing)
        return result, df

    df["DateParsed"] = pd.to_datetime(
        df["Date"].astype(str).str.strip(),
        format="%d-%b-%Y",
        errors="coerce",
    )

    result["invalid_dates"] = int(df["DateParsed"].isna().sum())

    valid_dates = df["DateParsed"].dropna()

    if not valid_dates.empty:
        result["date_min"] = valid_dates.min().strftime("%Y-%m-%d")
        result["date_max"] = valid_dates.max().strftime("%Y-%m-%d")

    result["unique_dates"] = int(valid_dates.nunique())
    result["duplicate_dates"] = int(
        valid_dates.duplicated(keep=False).sum()
    )

    result["duplicate_rows"] = int(
        df.drop(columns=["DateParsed"]).duplicated().sum()
    )

    result["symbols"] = ";".join(
        sorted(df["Symbol"].dropna().astype(str).str.strip().unique())
    )
    result["series"] = ";".join(
        sorted(df["Series"].dropna().astype(str).str.strip().unique())
    )

    return result, df


def main():
    if not SOURCE_DIR.exists():
        raise FileNotFoundError(
            f"Source directory not found: {SOURCE_DIR}"
        )

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Audit output already exists: {OUTPUT_DIR}. "
            "Rename it or choose a new output folder; "
            "this script will not overwrite it."
        )

    files = sorted(SOURCE_DIR.rglob("*.csv"))
    files = [p for p in files if p.name.lower() != "manifest.csv"]

    if not files:
        raise FileNotFoundError("No company CSV files found.")

    file_results = []
    company_frames = {}
    issue_rows = []
    gap_rows = []
    duplicate_rows = []

    print(f"Source files found: {len(files)}")

    for path in files:
        result, df = inspect_file(path)
        file_results.append(result)

        if df is None or df.empty:
            continue

        if "DateParsed" not in df.columns:
            continue

        company = path.parent.name
        company_frames.setdefault(company, []).append(
            (path.name, df.copy())
        )

        # Numeric validation.
        for col in PRICE_COLUMNS:
            if col not in df.columns:
                continue

            parsed = df[col].map(clean_number)
            invalid_mask = parsed.isna() & df[col].notna() & (
                df[col].astype(str).str.strip() != ""
            )

            for idx in df.index[invalid_mask]:
                issue_rows.append({
                    "company": company,
                    "file": path.name,
                    "row_index": int(idx),
                    "date": df.loc[idx, "Date"],
                    "issue": f"NON_NUMERIC_{col}",
                    "value": df.loc[idx, col],
                })

            if col in [
                "Open Price", "High Price", "Low Price", "Close Price"
            ]:
                bad_mask = parsed.notna() & (parsed <= 0)

                for idx in df.index[bad_mask]:
                    issue_rows.append({
                        "company": company,
                        "file": path.name,
                        "row_index": int(idx),
                        "date": df.loc[idx, "Date"],
                        "issue": f"NON_POSITIVE_{col}",
                        "value": df.loc[idx, col],
                    })

            df[f"__{col}"] = parsed

        # OHLC consistency checks.
        required_ohlc = [
            "__Open Price",
            "__High Price",
            "__Low Price",
            "__Close Price",
        ]

        if all(c in df.columns for c in required_ohlc):
            valid = df[required_ohlc].notna().all(axis=1)

            bad_high = valid & (
                df["__High Price"]
                < df[["__Open Price", "__Low Price", "__Close Price"]].max(axis=1)
            )
            bad_low = valid & (
                df["__Low Price"]
                > df[["__Open Price", "__High Price", "__Close Price"]].min(axis=1)
            )

            for idx in df.index[bad_high | bad_low]:
                issue_rows.append({
                    "company": company,
                    "file": path.name,
                    "row_index": int(idx),
                    "date": df.loc[idx, "Date"],
                    "issue": "OHLC_INCONSISTENCY",
                    "value": "",
                })

    # Cross-batch and company-level checks.
    company_results = []

    for company, batches in sorted(company_frames.items()):
        combined_parts = []

        for filename, frame in batches:
            part = frame.copy()
            part["SourceFile"] = filename
            combined_parts.append(part)

        combined = pd.concat(combined_parts, ignore_index=True)
        valid = combined.dropna(subset=["DateParsed"]).copy()
        valid = valid.sort_values("DateParsed")

        duplicate_mask = valid.duplicated(
            subset=["DateParsed"], keep=False
        )
        duplicates = valid[duplicate_mask]

        for _, row in duplicates.iterrows():
            duplicate_rows.append({
                "company": company,
                "date": row["DateParsed"].strftime("%Y-%m-%d"),
                "source_file": row["SourceFile"],
                "symbol": row.get("Symbol", ""),
                "close_price": row.get("Close Price", ""),
            })

        unique_dates = (
            valid[["DateParsed"]]
            .drop_duplicates()
            .sort_values("DateParsed")["DateParsed"]
        )

        dates = list(unique_dates)

        for previous, current in zip(dates, dates[1:]):
            calendar_gap = (current - previous).days

            if calendar_gap > 10:
                gap_rows.append({
                    "company": company,
                    "previous_date": previous.strftime("%Y-%m-%d"),
                    "next_date": current.strftime("%Y-%m-%d"),
                    "calendar_days_between": calendar_gap,
                    "review": "INVESTIGATE; do not interpolate",
                })

        company_results.append({
            "company": company,
            "files_with_data": len(batches),
            "total_rows": len(combined),
            "unique_dates": len(dates),
            "duplicate_date_rows": int(duplicate_mask.sum()),
            "date_min": (
                dates[0].strftime("%Y-%m-%d") if dates else None
            ),
            "date_max": (
                dates[-1].strftime("%Y-%m-%d") if dates else None
            ),
        })

    # Create a new output directory only after successful inspection.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)

    pd.DataFrame(file_results).to_csv(
        OUTPUT_DIR / "file_audit.csv", index=False
    )
    pd.DataFrame(company_results).to_csv(
        OUTPUT_DIR / "company_audit.csv", index=False
    )
    pd.DataFrame(issue_rows).to_csv(
        OUTPUT_DIR / "data_quality_issues.csv", index=False
    )
    pd.DataFrame(gap_rows).to_csv(
        OUTPUT_DIR / "date_gaps_over_10_days.csv", index=False
    )
    pd.DataFrame(duplicate_rows).to_csv(
        OUTPUT_DIR / "duplicate_dates.csv", index=False
    )

    print("\nAUDIT COMPLETED")
    print(f"Files inspected: {len(file_results)}")
    print(f"Companies with data: {len(company_results)}")
    print(f"Empty/error files: {sum(r['status'] != 'OK' for r in file_results)}")
    print(f"Quality issues: {len(issue_rows)}")
    print(f"Large date gaps: {len(gap_rows)}")
    print(f"Duplicate-date records: {len(duplicate_rows)}")
    print(f"\nReports saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

