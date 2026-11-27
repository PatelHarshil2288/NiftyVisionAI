from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FILE = ROOT / "data" / "processed" / "event_review.csv"

VERIFIED_5_TO_1 = {
    ("AXISBANK", "2014-07-28"),
    ("BRITANNIA", "2010-09-08"),
    ("GRASIM", "2016-10-06"),
    ("HDFC", "2010-08-18"),
    ("HDFCBANK", "2011-07-14"),
    ("HEROHONDA", "2001-03-14"),
    ("ICICIBANK", "2014-12-04"),
    ("MUNDRAPORT", "2010-09-23"),
    ("SUNPHARMA", "2010-11-25"),
    ("TATAMOTORS", "2011-09-12"),
}


def main():
    df = pd.read_csv(FILE)
    df["Date"] = pd.to_datetime(df["Date"]).dt.strftime("%Y-%m-%d")

    verified_count = 0

    for symbol, date in VERIFIED_5_TO_1:
        mask = (df["Symbol"] == symbol) & (df["Date"] == date)

        if mask.any():
            df.loc[mask, "Verification_Status"] = (
                "Verified - 5:1 corporate action confirmed"
            )
            df.loc[mask, "Review_Notes"] = (
                "Confirmed 5-for-1 stock split on event date."
            )
            verified_count += int(mask.sum())
        else:
            print(f"Not found: {symbol} on {date}")

    # ONGC: verified action, but actual combined factor is 4:1.
    mask = (df["Symbol"] == "ONGC") & (df["Date"] == "2011-02-08")
    df.loc[mask, "Possible_Adjustment_Class"] = (
        "Verified 4:1 combined corporate action"
    )
    df.loc[mask, "Verification_Status"] = (
        "Verified - 4:1 split plus bonus"
    )
    df.loc[mask, "Review_Notes"] = (
        "₹10 to ₹5 split (2:1) plus 1:1 bonus; "
        "combined share factor is 4, not 5."
    )

    # CIPLA: split confirmed, but event date differs by one day.
    mask = (df["Symbol"] == "CIPLA") & (df["Date"] == "2004-05-12")
    df.loc[mask, "Review_Notes"] = (
        "5:1 split confirmed with ex-date 2004-05-11; "
        "event row is dated 2004-05-12. Verify date alignment."
    )

    # UNIPHOS: no matching action verified yet.
    mask = (df["Symbol"] == "UNIPHOS") & (df["Date"] == "2005-09-27")
    df.loc[mask, "Review_Notes"] = (
        "No matching corporate action verified in sources checked; "
        "keep unverified and investigate historical symbol/company."
    )

    df.to_csv(FILE, index=False)

    print(f"Verified exact 5:1 events: {verified_count}")
    print("ONGC classified separately as a 4:1 combined action.")
    print("CIPLA and UNIPHOS remain unverified.")
    print(f"Saved: {FILE}")


if __name__ == "__main__":
    main()
