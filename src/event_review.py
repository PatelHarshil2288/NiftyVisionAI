from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = ROOT / "data" / "processed" / "price_anomalies.csv"
OUTPUT_FILE = ROOT / "data" / "processed" / "event_review.csv"


def classify_ratio(ratio):
    if pd.isna(ratio):
        return "No ratio available"

    if 0.08 <= ratio <= 0.12:
        return "Possible 10:1 price-scale change"

    if 0.16 <= ratio <= 0.24:
        return "Possible 5:1 price-scale change"

    if 0.40 <= ratio <= 0.60:
        return "Possible 2:1 price-scale change"

    if 1.80 <= ratio <= 2.20:
        return "Possible 1:2 reverse-scale change"

    return "Other / manual review"


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    required_columns = [
        "Symbol",
        "Date",
        "Close_to_PrevClose_Ratio",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

    df["Possible_Adjustment_Class"] = (
        df["Close_to_PrevClose_Ratio"].apply(classify_ratio)
    )

    df["Verification_Status"] = "Unverified"
    df["Review_Notes"] = (
        "Possible price-scale discontinuity. "
        "Verify against official corporate-action records."
    )

    df = df.sort_values(
        ["Possible_Adjustment_Class", "Symbol", "Date"]
    )

    df.to_csv(OUTPUT_FILE, index=False)

    print("Event review file created successfully.")
    print(f"Output: {OUTPUT_FILE}")
    print(f"Rows: {len(df):,}")

    print("\nClassification summary:")
    print(
        df["Possible_Adjustment_Class"]
        .value_counts()
        .to_string()
    )


if __name__ == "__main__":
    main()