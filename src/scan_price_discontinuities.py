import numpy as np
import pandas as pd

df = pd.read_csv("data/processed/nifty50_features.csv")
df["Date"] = pd.to_datetime(df["Date"])

df = df[
    (df["Date"] >= "2011-01-01")
    & (df["Date"] <= "2021-04-30")
].sort_values(["Symbol", "Date"])

df["Previous_Record_Close"] = (
    df.groupby("Symbol")["Close"].shift(1)
)

# Compare prior recorded close with today's Open
df["Scale_Ratio"] = (
    df["Previous_Record_Close"] / df["Open"]
)

common_ratios = [2, 3, 4, 5, 10]

df["Nearest_Ratio"] = df["Scale_Ratio"].apply(
    lambda x: min(common_ratios, key=lambda r: abs(x - r))
    if pd.notna(x) and x > 0
    else np.nan
)

df["Ratio_Difference"] = (
    df["Scale_Ratio"] - df["Nearest_Ratio"]
).abs()

suspects = df[
    (df["Scale_Ratio"] >= 1.5)
    & (df["Ratio_Difference"] <= 0.25)
].copy()

columns = [
    "Date",
    "Symbol",
    "Previous_Record_Close",
    "Open",
    "High",
    "Low",
    "Close",
    "Scale_Ratio",
    "Nearest_Ratio",
]

suspects = suspects.sort_values(
    "Scale_Ratio",
    ascending=False,
)

suspects[columns].to_csv(
    "data/processed/price_scale_discontinuity_candidates.csv",
    index=False,
)

print("Candidate rows:", len(suspects))
print(suspects[columns].round(4).head(50).to_string(index=False))
print(
    "\nSaved to data/processed/"
    "price_scale_discontinuity_candidates.csv"
)