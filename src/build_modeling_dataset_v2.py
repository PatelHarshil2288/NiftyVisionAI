from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
INPUT = ROOT / "data" / "processed" / "ml_dataset_v2.csv"
OUTPUT = ROOT / "data" / "processed" / "modeling_dataset_v2.csv"

df = pd.read_csv(INPUT)

# Retain only valid chronological modelling splits.
df = df[df["Split"].isin(["Train", "Validation", "Test"])].copy()

# Engineer price-action features.
df["Open_to_PrevClose"] = df["Open"] / df["Prev Close"] - 1
df["High_to_PrevClose"] = df["High"] / df["Prev Close"] - 1
df["Low_to_PrevClose"] = df["Low"] / df["Prev Close"] - 1
df["Close_to_Open"] = df["Close"] / df["Open"] - 1
df["VWAP_to_Close"] = df["VWAP"] / df["Close"] - 1

FEATURES = [
    "Daily_Return",
    "Log_Return",
    "Volatility_21D",
    "Volatility_21D_Annualized",
    "Open_to_PrevClose",
    "High_to_PrevClose",
    "Low_to_PrevClose",
    "Close_to_Open",
    "VWAP_to_Close"
]

# Remove rows without the complete baseline feature set.
before = len(df)
df = df.dropna(subset=FEATURES).copy()
removed = before - len(df)

# Verify that every model feature is finite.
if not np.isfinite(df[FEATURES].to_numpy()).all():
    raise ValueError("Non-finite values found in model features.")

if df[FEATURES].isna().any().any():
    raise ValueError("Missing values remain in model features.")

if df["Target_Return_5D"].isna().any():
    raise ValueError("Missing target values detected.")

if df.duplicated(["Date", "Symbol"]).any():
    raise ValueError("Duplicate Date-Symbol keys detected.")

# Preserve source columns and metadata for traceability.
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT, index=False)

print("\n===== MODEL-READY DATASET V2 =====")
print("Output:", OUTPUT)
print("Rows before warm-up filtering:", before)
print("Warm-up rows removed:", removed)
print("Final rows:", len(df))
print("Unique symbols:", df["Symbol"].nunique())

print("\nSplit counts:")
print(df["Split"].value_counts().to_string())

print("\nFeature columns:")
for feature in FEATURES:
    print("-", feature)

print("\nMissing feature values:", int(df[FEATURES].isna().sum().sum()))
print("Infinite feature values:", int(
    np.isinf(df[FEATURES].to_numpy()).sum()
))
print("Missing targets:", int(df["Target_Return_5D"].isna().sum()))
print("Duplicate keys:", int(df.duplicated(["Date", "Symbol"]).sum()))

print("\nTarget statistics:")
print(df["Target_Return_5D"].describe().to_string())

print("\nModel-ready dataset created. Original dataset unchanged.")
