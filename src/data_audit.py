
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "NIFTY50_all.csv"


def audit_dataset(path: Path = RAW_DATA_PATH) -> None:
    """Print a reproducible quality and coverage audit of the raw dataset."""
    df = pd.read_csv(path)
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

    print("\n=== NiftyVisionAI: Raw Data Audit ===")
    print(f"File: {path}")
    print(f"Rows: {len(df):,}")
    print(f"Columns: {len(df.columns)}")
    print(f"Date range: {df['Date'].min()} to {df['Date'].max()}")
    print(f"Unique symbol strings: {df['Symbol'].nunique()}")

    print("\n=== Data Quality ===")
    print(f"Exact duplicate rows: {df.duplicated().sum():,}")
    print(
        "Duplicate Date + Symbol:",
        f"{df.duplicated(['Date', 'Symbol']).sum():,}",
    )
    print(f"Invalid dates: {df['Date'].isna().sum():,}")

    print("\nMissing values:")
    print(df.isna().sum().to_string())

    print("\n=== Latest Date Coverage ===")
    latest_date = df["Date"].max()
    latest = df.loc[df["Date"] == latest_date]

    print(f"Latest date: {latest_date.date()}")
    print(f"Symbols on latest date: {latest['Symbol'].nunique()}")

    print("\n=== Records per Year ===")
    yearly_counts = df.groupby(df["Date"].dt.year).size()
    print(yearly_counts.to_string())


if __name__ == "__main__":
    audit_dataset()
