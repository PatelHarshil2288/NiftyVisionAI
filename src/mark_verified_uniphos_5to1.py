from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FILE = ROOT / "data" / "processed" / "event_review.csv"

df = pd.read_csv(FILE)
df["Date"] = pd.to_datetime(df["Date"]).dt.strftime("%Y-%m-%d")

mask = (
    (df["Symbol"] == "UNIPHOS")
    & (df["Date"] == "2005-09-27")
)

if not mask.any():
    raise ValueError("UNIPHOS 2005-09-27 event not found")

df.loc[mask, "Verification_Status"] = (
    "Verified - corporate action confirmed"
)
df.loc[mask, "Possible_Adjustment_Class"] = (
    "Verified 5:1 split"
)

note = (
    "Company annual report confirms September 2005 face-value "
    "split from ₹10 to ₹2; split date 2005-09-27."
)

old_notes = df.loc[mask, "Review_Notes"].fillna("")
df.loc[mask, "Review_Notes"] = old_notes.apply(
    lambda old: f"{old} | {note}".strip(" |")
)

df.to_csv(FILE, index=False)

print("Updated UNIPHOS 2005-09-27")
print("Status: Verified 5:1 split")
print(f"Saved: {FILE}")
