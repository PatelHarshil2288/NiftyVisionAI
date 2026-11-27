from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
INPUT_FILE = ROOT / "data" / "processed" / "nifty50_features.csv"
OUTPUT_FILE = ROOT / "data" / "processed" / "history_gap_audit.csv"

df = pd.read_csv(INPUT_FILE, parse_dates=["Date"])
df = df.sort_values(["Symbol", "Date"]).reset_index(drop=True)

grouped = df.groupby("Symbol", sort=False)

df["Previous_Record_Date"] = grouped["Date"].shift(1)
df["Previous_Record_Close"] = grouped["Close"].shift(1)

df["Gap_Days"] = (
    df["Date"] - df["Previous_Record_Date"]
).dt.days

df["Return_From_PrevClose"] = (
    df["Close"] / df["Prev Close"] - 1
)

df["PrevClose_Matches_Previous_Record"] = (
    (df["Prev Close"] - df["Previous_Record_Close"]).abs()
    <= 0.01
)

gaps = df[df["Gap_Days"] > 7].copy()

gaps["Gap_Category"] = gaps["Gap_Days"].apply(
    lambda days: (
        "Major history gap"
        if days > 90
        else "Extended history gap"
    )
)

columns = [
    "Date",
    "Symbol",
    "Previous_Record_Date",
    "Gap_Days",
    "Previous_Record_Close",
    "Prev Close",
    "Open",
    "Close",
    "Daily_Return",
    "Return_From_PrevClose",
    "PrevClose_Matches_Previous_Record",
    "Gap_Category",
]

gaps[columns].to_csv(OUTPUT_FILE, index=False)

print("History gap audit complete.")
print("Rows with gaps > 7 days:", len(gaps))
print("Output:", OUTPUT_FILE)
print("\nGap categories:")
print(gaps["Gap_Category"].value_counts().to_string())
print("\nAudit records:")
print(gaps[columns].to_string(index=False))