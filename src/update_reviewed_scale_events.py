from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FILE = ROOT / "data" / "processed" / "event_review.csv"

df = pd.read_csv(FILE)
df["Date"] = pd.to_datetime(df["Date"]).dt.strftime("%Y-%m-%d")

# Verified 2:1 bonus events
verified = {
    ("HDFC", "2002-12-12"): (
        "Verified 2:1 bonus",
        "1:1 bonus issue; ex-date 2002-12-12."
    ),
    ("IOC", "2009-10-29"): (
        "Verified 2:1 bonus",
        "1:1 bonus issue; ex-date 2009-10-29."
    ),
    ("IOC", "2016-10-18"): (
        "Verified 2:1 bonus",
        "1:1 bonus issue; ex-date 2016-10-18."
    ),
    ("IOC", "2018-03-15"): (
        "Verified 2:1 bonus",
        "1:1 bonus issue; ex-date 2018-03-15."
    ),
    ("ZEEL", "2010-11-11"): (
        "Verified 2:1 bonus",
        "1:1 bonus issue; ex-date 2010-11-11."
    ),
}

# Reviewed first trading dates; not reverse splits
not_splits = {
    ("MUNDRAPORT", "2007-11-27"): (
        "IPO listing / initial price baseline - not a split",
        "Mundra Port began exchange trading on 2007-11-27. "
        "No reverse split indicated by this event."
    ),
    ("POWERGRID", "2007-10-05"): (
        "IPO listing / initial price baseline - not a split",
        "Power Grid listed on 2007-10-05 at a premium to its "
        "₹52 IPO price. First-day market movement, not a reverse split."
    ),
}

updated = 0

for events, status in [(verified, "Verified - corporate action confirmed"),
                       (not_splits, "Reviewed - not a corporate action scale change")]:
    for (symbol, date), (event_class, note) in events.items():
        mask = (df["Symbol"] == symbol) & (df["Date"] == date)

        if not mask.any():
            print(f"NOT FOUND: {symbol} {date}")
            continue

        df.loc[mask, "Verification_Status"] = status
        df.loc[mask, "Possible_Adjustment_Class"] = event_class

        old_notes = df.loc[mask, "Review_Notes"].fillna("")
        df.loc[mask, "Review_Notes"] = old_notes.apply(
            lambda old: f"{old} | {note}".strip(" |")
        )

        updated += int(mask.sum())
        print(f"Updated: {symbol} {date}")

df.to_csv(FILE, index=False)

print(f"\nUpdated rows: {updated}")
print(f"Saved: {FILE}")