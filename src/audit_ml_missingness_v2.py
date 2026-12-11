from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FILE = ROOT / "data" / "processed" / "ml_dataset_v2.csv"

df = pd.read_csv(FILE, parse_dates=["Date"])

columns = [
    "Trades",
    "Deliverable Volume",
    "%Deliverble",
    "Daily_Return",
    "Log_Return",
    "Volatility_21D",
    "Volatility_21D_Annualized"
]

print("\n===== MISSING DATA BY SPLIT =====")
print(df.groupby("Split")[columns].agg(
    lambda x: x.isna().sum()
).to_string())

print("\n===== MISSING DATA BY YEAR =====")
df["Year"] = df["Date"].dt.year

yearly = df.groupby("Year")[columns].agg(
    lambda x: x.isna().sum()
)

print(yearly.to_string())

print("\n===== MISSING DATA BY SYMBOL =====")
symbol_missing = df.groupby("Symbol")[columns].agg(
    lambda x: x.isna().sum()
)

print(symbol_missing.sum().to_string())
print("\nStocks with the most missing Trades:")
print(symbol_missing["Trades"].sort_values(ascending=False).head(15).to_string())

print("\nAudit complete. No files modified.")
