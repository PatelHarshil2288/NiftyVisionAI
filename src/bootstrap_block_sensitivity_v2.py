from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed" / "final_test_predictions_v2.csv"
OUT = ROOT / "data" / "processed"

N_BOOTSTRAPS = 1000
BLOCK_LENGTHS = [5, 10, 20, 40]
RANDOM_STATE = 42

df = pd.read_csv(DATA, parse_dates=["Date"])
df = df.sort_values(["Date", "Symbol"]).reset_index(drop=True)

dates = np.sort(df["Date"].unique())
n_dates = len(dates)

date_values = df["Date"].to_numpy()
date_groups = {
    date: np.flatnonzero(date_values == date)
    for date in dates
}

y = df["Event"].to_numpy(dtype=int)

scores = {
    "Compact_Logistic": df["Compact_Logistic_Probability"].to_numpy(),
    "Volatility_21D": df["Volatility_21D_Rank_Score"].to_numpy(),
    "Absolute_Daily_Return": df["Absolute_Daily_Return_Rank_Score"].to_numpy()
}

comparisons = [
    ("Logistic_vs_Volatility", "Compact_Logistic", "Volatility_21D"),
    ("Logistic_vs_Absolute_Return", "Compact_Logistic", "Absolute_Daily_Return")
]

rng = np.random.default_rng(RANDOM_STATE)
summary_rows = []

for block_length in BLOCK_LENGTHS:

    differences = {label: [] for label, _, _ in comparisons}

    print(f"\nBlock length: {block_length} trading days")

    for replicate in range(N_BOOTSTRAPS):

        sampled_indices = []
        dates_needed = n_dates

        while dates_needed > 0:
            start = int(rng.integers(0, n_dates))
            block_size = min(block_length, dates_needed)

            for offset in range(block_size):
                date = dates[(start + offset) % n_dates]
                sampled_indices.extend(date_groups[date].tolist())

            dates_needed -= block_size

        indices = np.asarray(sampled_indices, dtype=int)
        actual = y[indices]

        if np.unique(actual).size < 2:
            continue

        ap = {
            name: average_precision_score(actual, score[indices])
            for name, score in scores.items()
        }

        for label, model_a, model_b in comparisons:
            differences[label].append(ap[model_a] - ap[model_b])

        if (replicate + 1) % 250 == 0:
            print(f"  Completed {replicate + 1}/{N_BOOTSTRAPS}")

    for label, values in differences.items():
        values = np.asarray(values)

        lower, upper = np.percentile(values, [2.5, 97.5])

        summary_rows.append({
            "Block_Length_Days": block_length,
            "Comparison": label,
            "Replicates": len(values),
            "Mean_AP_Difference": values.mean(),
            "CI_2.5_Pct": lower,
            "CI_97.5_Pct": upper,
            "Fraction_Positive": (values > 0).mean()
        })

summary = pd.DataFrame(summary_rows)

print("\n===== BLOCK-LENGTH SENSITIVITY =====")
print(summary.to_string(
    index=False,
    float_format=lambda x: f"{x:.6f}"
))

summary.to_csv(
    OUT / "bootstrap_block_sensitivity_v2.csv",
    index=False
)

print("\nSaved bootstrap_block_sensitivity_v2.csv")
print("Block-length sensitivity analysis complete.")
