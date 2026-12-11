from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FILE = ROOT / "data" / "processed" / "ml_dataset_v2.csv"

df = pd.read_csv(FILE)

print("\n===== ML DATASET V2: FEATURE AUDIT =====")

print("\nColumn names:")
for col in df.columns:
    print("-", col)

print("\nMissing values:")
missing = df.isna().sum()
print(missing[missing > 0].to_string() if missing.sum() else "None")

print("\nMissing values by split:")
print(df.groupby("Split").apply(
    lambda x: x.isna().sum().sum(),
    include_groups=False
).to_string())

print("\nInfinite numeric values:")
numeric = df.select_dtypes(include=[np.number])
infinite = pd.Series(
    np.isinf(numeric).sum(),
    index=numeric.columns
)
print(infinite[infinite > 0].to_string() if infinite.sum() else "None")

print("\nTarget and metadata columns:")
print(["Target_Date", "Target_Return_5D", "Split"])

print("\nDataset dimensions:", df.shape)
print("Audit complete. No files modified.")
