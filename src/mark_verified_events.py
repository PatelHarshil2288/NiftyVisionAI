from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
FILE = ROOT / "data" / "processed" / "event_review.csv"

VERIFIED_EVENTS = {
    ("BAJFINANCE", "2016-09-08"): (
        "Corporate action confirmed: 5-for-1 subdivision plus 1:1 bonus "
        "(combined 10 shares for each original share)."
    ),
    ("EICHERMOT", "2020-08-24"): (
        "Corporate action confirmed: face value subdivision from ₹10 to ₹1."
    ),
    ("JSWSTEEL", "2017-01-04"): (
        "Corporate action confirmed: face value subdivision from ₹10 to ₹1."
    ),
    ("HINDLEVER", "2000-07-05"): (
        "Corporate action confirmed: face value subdivision from ₹10 to ₹1."
    ),
    ("SBIN", "2014-11-20"): (
        "Corporate action confirmed: face value subdivision from ₹10 to ₹1."
    ),
    ("ASIANPAINT", "2013-07-30"): (
        "Corporate action confirmed: face value subdivision from ₹10 to ₹1."
    ),
    ("HINDALC0", "2005-08-30"): (
        "Corporate action confirmed: face value subdivision from ₹10 to ₹1."
    ),
}


def main():
    df = pd.read_csv(FILE)
    df["Date"] = pd.to_datetime(df["Date"]).dt.strftime("%Y-%m-%d")

    updated = 0

    for (symbol, date), note in VERIFIED_EVENTS.items():
        mask = (df["Symbol"] == symbol) & (df["Date"] == date)

        if mask.any():
            df.loc[mask, "Verification_Status"] = (
                "Verified - corporate action confirmed"
            )
            df.loc[mask, "Review_Notes"] = note
            updated += int(mask.sum())
        else:
            print(f"Not found: {symbol} on {date}")

    df.to_csv(FILE, index=False)

    print(f"Updated verified events: {updated}")
    print(f"Saved: {FILE}")


if __name__ == "__main__":
    main()
