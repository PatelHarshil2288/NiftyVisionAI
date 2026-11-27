from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FILE = ROOT / "data" / "processed" / "event_review.csv"

df = pd.read_csv(FILE)

unverified = df[
    df["Verification_Status"].str.contains(
        "unverified", case=False, na=False
    )
].copy()

print("Unverified review rows:", len(unverified))
print("\nPossible adjustment classes:")
print(unverified["Possible_Adjustment_Class"].value_counts().to_string())

flag_columns = [
    "Extreme_Return_Flag",
    "Large_Overnight_Gap_Flag",
    "OHLC_Consistency_Flag",
]

print("\nFlag counts among unverified rows:")

for column in flag_columns:
    if column not in unverified.columns:
        print(f"\n{column}: column not found")
        continue

    print(f"\n{column}:")
    print(unverified[column].value_counts(dropna=False).to_string())

print("\nFlag combinations:")
print(
    unverified[flag_columns]
    .fillna("Missing")
    .astype(str)
    .value_counts()
    .to_string()
)