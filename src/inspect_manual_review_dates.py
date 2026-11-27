from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FILE = ROOT / "data" / "processed" / "event_review.csv"

df = pd.read_csv(FILE)
df["Date"] = pd.to_datetime(df["Date"])

unverified = df[
    df["Verification_Status"].str.contains(
        "unverified", case=False, na=False
    )
].copy()

print("Unverified rows:", len(unverified))
print("Unique dates:", unverified["Date"].nunique())

print("\nDates with the most flagged symbols:")
date_counts = (
    unverified.groupby("Date")
    .agg(
        flagged_symbols=("Symbol", "nunique"),
        symbols=("Symbol", lambda x: ", ".join(sorted(set(x))))
    )
    .sort_values("flagged_symbols", ascending=False)
)

print(date_counts.head(20).to_string())

print("\nAll unverified events on dates with 3+ symbols:")
busy_dates = date_counts[date_counts["flagged_symbols"] >= 3].index

print(
    unverified[unverified["Date"].isin(busy_dates)]
    [["Date", "Symbol", "Daily_Return",
      "Close_to_PrevClose_Ratio",
      "Extreme_Return_Flag",
      "Large_Overnight_Gap_Flag"]]
    .sort_values(["Date", "Symbol"])
    .to_string(index=False)
)