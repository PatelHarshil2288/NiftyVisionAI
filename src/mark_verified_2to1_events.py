
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FILE = ROOT / "data" / "processed" / "event_review.csv"

VERIFIED_EVENTS = {
    ("BPCL", "2000-12-20"),
    ("BPCL", "2012-07-13"),
    ("BPCL", "2016-07-13"),
    ("BRITANNIA", "2018-11-29"),
    ("GAIL", "2019-07-09"),
    ("HCLTECH", "2007-03-15"),
    ("HCLTECH", "2015-03-19"),
    ("HCLTECH", "2019-12-05"),
    ("HDFCBANK", "2019-09-19"),
    ("INFY", "2014-12-02"),
    ("INFY", "2015-06-15"),
    ("INFY", "2018-09-04"),
    ("KOTAKBANK", "2004-08-25"),
    ("KOTAKBANK", "2010-09-13"),
    ("KOTAKBANK", "2015-07-08"),
    ("M&M", "2005-09-01"),
    ("M&M", "2010-03-29"),
    ("M&M", "2017-12-21"),
    ("RELIANCE", "2009-11-26"),
    ("RELIANCE", "2017-09-07"),
    ("SUNPHARMA", "2003-01-13"),
    ("SUNPHARMA", "2004-05-27"),
    ("SUNPHARMA", "2013-07-29"),
    ("TCS", "2006-07-28"),
    ("TCS", "2009-06-16"),
    ("TCS", "2018-05-31"),
    ("WIPRO", "2005-08-22"),
    ("WIPRO", "2017-06-13"),
}


def main():
    df = pd.read_csv(FILE)
    df["Date"] = pd.to_datetime(df["Date"]).dt.strftime("%Y-%m-%d")

    updated = 0

    for symbol, date in VERIFIED_EVENTS:
        mask = (df["Symbol"] == symbol) & (df["Date"] == date)

        if mask.any():
            df.loc[mask, "Verification_Status"] = (
                "Verified - corporate action confirmed"
            )
            df.loc[mask, "Review_Notes"] = (
                "Historical corporate action confirmed on exact event date. "
                "Split/bonus details reviewed separately; original prices "
                "remain unchanged."
            )
            updated += int(mask.sum())
        else:
            print(f"Not found: {symbol} on {date}")

    # Asian Paints: exact date, but 3:5 bonus (1.6x), not 2:1.
    mask = (df["Symbol"] == "ASIANPAINT") & (df["Date"] == "2000-08-02")
    df.loc[mask, "Possible_Adjustment_Class"] = (
        "Verified 1.6:1 bonus - not 2:1"
    )
    df.loc[mask, "Verification_Status"] = (
        "Verified - 3:5 bonus confirmed"
    )
    df.loc[mask, "Review_Notes"] = (
        "Bonus of 3 shares for every 5 held; total share factor 1.6. "
        "Exact ex-date confirmed, but this is not a 2:1 action."
    )

    # Kotak Bank: exact date, but 3:2 bonus (2.5x), not 2:1.
    mask = (df["Symbol"] == "KOTAKBANK") & (df["Date"] == "2005-08-25")
    df.loc[mask, "Possible_Adjustment_Class"] = (
        "Verified 2.5:1 bonus - not 2:1"
    )
    df.loc[mask, "Verification_Status"] = (
        "Verified - 3:2 bonus confirmed"
    )
    df.loc[mask, "Review_Notes"] = (
        "Bonus of 3 shares for every 2 held; total share factor 2.5. "
        "Exact ex-date confirmed; price ratio requires separate review."
    )

    df.to_csv(FILE, index=False)

    print(f"Updated exact-date corporate actions: {updated}")
    print("Asian Paints and Kotak 2005 classified with their actual ratios.")
    print(f"Saved: {FILE}")


if __name__ == "__main__":
    main()
