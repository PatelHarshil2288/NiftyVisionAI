
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FILE = ROOT / "data" / "processed" / "event_review.csv"

# Confirmed corporate-action events
EVENTS = {
    ("BAJAJ-AUTO", "2010-09-08"): (
        "Verified 2:1 bonus",
        "1:1 bonus issue confirmed; two shares for each one held."
    ),
    ("BHARTIARTL", "2009-07-24"): (
        "Verified 2:1 split",
        "Face value split from ₹10 to ₹5."
    ),
    ("DRREDDY", "2006-08-28"): (
        "Verified 2:1 bonus",
        "1:1 bonus issue confirmed."
    ),
    ("INFOSYSTCH", "2000-01-27"): (
        "Verified 2:1 split - date mismatch",
        "Infosys ₹10 to ₹5 split; effective date 2000-01-24, "
        "dataset event recorded 2000-01-27."
    ),
    ("INFOSYSTCH", "2006-07-13"): (
        "Verified 2:1 bonus",
        "1:1 bonus issue confirmed."
    ),
    ("ITC", "2010-08-03"): (
        "Verified 2:1 bonus",
        "1:1 bonus issue confirmed."
    ),
    ("LT", "2006-09-28"): (
        "Verified 2:1 bonus",
        "1:1 bonus issue confirmed."
    ),
    ("LT", "2008-10-01"): (
        "Verified 2:1 bonus",
        "1:1 bonus issue confirmed."
    ),
}

df = pd.read_csv(FILE)
df["Date"] = pd.to_datetime(df["Date"]).dt.strftime("%Y-%m-%d")

updated = 0

for (symbol, date), (event_class, note) in EVENTS.items():
    mask = (df["Symbol"] == symbol) & (df["Date"] == date)

    if not mask.any():
        print(f"NOT FOUND: {symbol} {date}")
        continue

    df.loc[mask, "Verification_Status"] = (
        "Verified - corporate action confirmed"
        if "date mismatch" not in event_class.lower()
        else "Verified - corporate action confirmed; event date offset"
    )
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
