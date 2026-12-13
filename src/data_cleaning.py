
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "NIFTY50_all.csv"
COMPRESSED_RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "NIFTY50_all.csv.xz"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_PATH = PROCESSED_DIR / "nifty50_cleaned.csv"


def clean_dataset() -> pd.DataFrame:
    """Load, validate, sort, and save the historical stock dataset."""
    if RAW_DATA_PATH.is_file():
        source = RAW_DATA_PATH
    elif COMPRESSED_RAW_DATA_PATH.is_file():
        source = COMPRESSED_RAW_DATA_PATH
    else:
        raise FileNotFoundError(
            f"Missing source data: provide {RAW_DATA_PATH} or {COMPRESSED_RAW_DATA_PATH}"
        )
    df = pd.read_csv(source)

    # Parse dates and remove rows where the date cannot be interpreted.
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    invalid_dates = df["Date"].isna().sum()

    if invalid_dates:
        print(f"Removing {invalid_dates} rows with invalid dates.")
        df = df.dropna(subset=["Date"])

    # Remove exact duplicate records, if any.
    duplicate_rows = df.duplicated().sum()

    if duplicate_rows:
        print(f"Removing {duplicate_rows} exact duplicate rows.")
        df = df.drop_duplicates()

    # Validate uniqueness of each stock's daily record.
    duplicate_keys = df.duplicated(["Date", "Symbol"]).sum()

    if duplicate_keys:
        raise ValueError(
            f"Found {duplicate_keys} duplicate Date + Symbol records. "
            "Resolve these before proceeding."
        )

    # Keep original symbol strings; do not merge historical names yet.
    df = df.sort_values(["Symbol", "Date"]).reset_index(drop=True)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)

    print("\n=== Cleaning Complete ===")
    print(f"Output: {OUTPUT_PATH}")
    print(f"Rows: {len(df):,}")
    print(f"Columns: {len(df.columns)}")
    print(f"Date range: {df['Date'].min().date()} to {df['Date'].max().date()}")
    print(f"Symbols: {df['Symbol'].nunique()}")
    print(f"Missing values preserved: {df.isna().sum().sum():,}")

    return df


if __name__ == "__main__":
    clean_dataset()
