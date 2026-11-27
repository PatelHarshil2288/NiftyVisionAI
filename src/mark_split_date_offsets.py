from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FILE = ROOT / "data" / "processed" / "event_review.csv"

EVENTS = {
    ("DRREDDY", "2001-10-15"): (
        "Dr. Reddy's 1:1 split ex-date was 2001-10-10. "
        "Dataset price discontinuity appears on 2001-10-15; "
        "close approximately halves from ₹1853.40 to ₹927.10. "
        "Verified with date offset. Preserve original data."
    ),
    ("HCLTECH", "2000-11-29"): (
        "HCL Technologies 1:1 split ex-date was 2000-11-27. "
        "Dataset price discontinuity appears on 2000-11-29; "
        "close approximately halves from ₹1306.75 to ₹646.25. "
        "Verified with date offset. Preserve original data."
    ),
}


def main():
    df = pd.read_csv(FILE)
    df["Date"] = pd.to_datetime(df["Date"]).dt.strftime("%Y-%m-%d")

    updated = 0

    for (symbol, date), note in EVENTS.items():
        mask = (df["Symbol"] == symbol) & (df["Date"] == date)

        if mask.any():
            df.loc[mask, "Verification_Status"] = (
                "Verified - split confirmed; event date offset"
            )
            df.loc[mask, "Possible_Adjustment_Class"] = (
                "Verified 2:1 split - date mismatch"
            )
            df.loc[mask, "Review_Notes"] = note
            updated += int(mask.sum())
        else:
            print(f"Not found: {symbol} on {date}")

    df.to_csv(FILE, index=False)

    print(f"Updated verified split events: {updated}")
    print(f"Saved: {FILE}")


if __name__ == "__main__":
    main()