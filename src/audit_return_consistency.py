
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FILE = ROOT / "data" / "processed" / "nifty50_features.csv"

df = pd.read_csv(FILE)
df["Date"] = pd.to_datetime(df["Date"])

df["Return_From_PrevClose"] = (
    df["Close"] / df["Prev Close"] - 1
)

df["Return_Difference"] = (
    df["Daily_Return"] - df["Return_From_PrevClose"]
)

# Ignore floating-point noise; report meaningful differences only.
TOLERANCE = 1e-8

valid = df["Return_Difference"].notna()
mismatches = df.loc[
    valid & (df["Return_Difference"].abs() > TOLERANCE)
].copy()

print("Rows:", len(df))
print("Duplicate Date-Symbol rows:",
      df.duplicated(["Date", "Symbol"]).sum())
print("Missing Daily_Return values:",
      df["Daily_Return"].isna().sum())
print("Meaningful return discrepancies:", len(mismatches))

if mismatches.empty:
    print("\nNo meaningful return discrepancies found.")
else:
    mismatches["Abs_Difference"] = (
        mismatches["Return_Difference"].abs()
    )

    print("\nReturn discrepancies:")
    print(
        mismatches.sort_values(
            "Abs_Difference", ascending=False
        )[
            [
                "Date", "Symbol", "Prev Close", "Close",
                "Daily_Return", "Return_From_PrevClose",
                "Return_Difference"
            ]
        ].to_string(index=False)
    )

print("\nLargest meaningful discrepancies:")
if not mismatches.empty:
    print(
        mismatches.nlargest(10, "Abs_Difference")[
            [
                "Date", "Symbol", "Prev Close", "Close",
                "Daily_Return", "Return_From_PrevClose",
                "Return_Difference"
            ]
        ].to_string(index=False)
    )
