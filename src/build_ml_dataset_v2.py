from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
INPUT = ROOT / "data" / "processed" / "nifty50_features_v2.csv"
OUTPUT = ROOT / "data" / "processed" / "ml_dataset_v2.csv"

TRAIN_END = pd.Timestamp("2014-11-24")
VALIDATION_END = pd.Timestamp("2018-02-07")
TEST_END = pd.Timestamp("2021-04-30")

df = pd.read_csv(INPUT, parse_dates=["Date"])

if df.duplicated(["Date", "Symbol"]).any():
    raise ValueError("Duplicate Date-Symbol keys found.")

df = df.sort_values(["Symbol", "Date"]).reset_index(drop=True)

# Construct five-observation forward targets.
grouped = df.groupby("Symbol", sort=False)
df["Target_Date"] = grouped["Date"].shift(-5)
future_close = grouped["Close"].shift(-5)
df["Target_Return_5D"] = future_close / df["Close"] - 1

# Independently validate targets BEFORE filtering rows.
check_target = future_close / df["Close"] - 1
valid_target = df["Target_Date"].notna() & df["Target_Return_5D"].notna()

if not np.allclose(
    df.loc[valid_target, "Target_Return_5D"].to_numpy(),
    check_target.loc[valid_target].to_numpy(),
    rtol=1e-10,
    atol=1e-12
):
    raise ValueError("Independent target validation failed.")

df = df.loc[valid_target].copy()

# Chronological split based on feature date.
df["Split"] = np.select(
    [
        df["Date"] <= TRAIN_END,
        (df["Date"] > TRAIN_END) & (df["Date"] <= VALIDATION_END),
        (df["Date"] > VALIDATION_END) & (df["Date"] <= TEST_END),
    ],
    ["Train", "Validation", "Test"],
    default="Outside_Period"
)

# Exclude targets crossing their respective split boundaries.
crosses_boundary = (
    ((df["Split"] == "Train") & (df["Target_Date"] > TRAIN_END))
    | ((df["Split"] == "Validation") & (df["Target_Date"] > VALIDATION_END))
    | ((df["Split"] == "Test") & (df["Target_Date"] > TEST_END))
)

df.loc[crosses_boundary, "Split"] = "Excluded"

if (df["Target_Date"] <= df["Date"]).any():
    raise ValueError("Target leakage detected.")

if not np.isfinite(df["Target_Return_5D"]).all():
    raise ValueError("Non-finite target returns detected.")

if df.duplicated(["Date", "Symbol"]).any():
    raise ValueError("Duplicate keys after target construction.")

# Save dates consistently.
df["Date"] = df["Date"].dt.strftime("%Y-%m-%d")
df["Target_Date"] = df["Target_Date"].dt.strftime("%Y-%m-%d")

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT, index=False)

print("\n===== ML DATASET V2 COMPLETE =====")
print("Input:", INPUT)
print("Output:", OUTPUT)
print("Rows:", len(df))
print("Columns:", len(df.columns))
print("Unique symbols:", df["Symbol"].nunique())

print("\nSplit counts:")
print(df["Split"].value_counts().to_string())

print("\nSplit date ranges:")
for split, g in df.groupby("Split"):
    print(
        split,
        "| feature:", g["Date"].min(), "to", g["Date"].max(),
        "| target:", g["Target_Date"].min(), "to", g["Target_Date"].max()
    )

print("\nTarget statistics:")
print(df["Target_Return_5D"].describe().to_string())

print("\nValidation checks:")
print("Duplicate Date-Symbol:", df.duplicated(["Date", "Symbol"]).sum())
print("Missing target:", df["Target_Return_5D"].isna().sum())
print("Target date <= feature date:",
      (pd.to_datetime(df["Target_Date"]) <= pd.to_datetime(df["Date"])).sum())
print("Boundary-excluded rows:", int((df["Split"] == "Excluded").sum()))
