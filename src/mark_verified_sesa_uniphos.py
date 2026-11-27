
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FILE = ROOT / "data" / "processed" / "event_review.csv"

EVENTS = {
    ("SESAGOA", "2005-02-16"): (
        "Verified 2:1 bonus",
        "Sesa Goa 1:1 bonus confirmed. Bonus action and price "
        "sequence support an ex-bonus scale change on this date."
    ),
    ("UNIPHOS", "2008-10-29"): (
        "Verified 2:1 bonus",
        "United Phosphorus 1:1 bonus confirmed; record date "
        "2008-10-31. Price sequence supports ex-bonus adjustment "
        "on 2008-10-29."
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
