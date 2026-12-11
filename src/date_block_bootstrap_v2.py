from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed" / "final_test_predictions_v2.csv"
OUT = ROOT / "data" / "processed"

N_BOOTSTRAPS = 500
BLOCK_LENGTH = 20
RANDOM_STATE = 42

df = pd.read_csv(DATA, parse_dates=["Date"])
df = df.sort_values(["Date", "Symbol"]).reset_index(drop=True)

required = [
    "Date",
    "Event",
    "Compact_Logistic_Probability",
    "Volatility_21D_Rank_Score",
    "Absolute_Daily_Return_Rank_Score"
]

if df[required].isna().any().any():
    raise ValueError("Missing values found in bootstrap input.")

dates = np.sort(df["Date"].unique())
n_dates = len(dates)

if n_dates < BLOCK_LENGTH:
    raise ValueError("Not enough unique dates for chosen block length.")

date_groups = {
    date: np.flatnonzero(df["Date"].to_numpy() == date)
    for date in dates
}

y = df["Event"].to_numpy(dtype=int)

scores = {
    "Compact_Logistic": df["Compact_Logistic_Probability"].to_numpy(),
    "Volatility_21D": df["Volatility_21D_Rank_Score"].to_numpy(),
    "Absolute_Daily_Return": df["Absolute_Daily_Return_Rank_Score"].to_numpy()
}

def average_precision(indices, score):
    return average_precision_score(y[indices], score[indices])

# Original full-test differences.
original = {
    name: average_precision(np.arange(len(df)), score)
    for name, score in scores.items()
}

print("Original full-test Average Precision:")
for name, value in original.items():
    print(f"{name}: {value:.6f}")

comparisons = [
    ("Logistic_vs_Volatility", "Compact_Logistic", "Volatility_21D"),
    ("Logistic_vs_Absolute_Return", "Compact_Logistic", "Absolute_Daily_Return")
]

rng = np.random.default_rng(RANDOM_STATE)
bootstrap_rows = []

print(f"\nRunning {N_BOOTSTRAPS} date-block bootstrap replicates...")
print(f"Unique test dates: {n_dates}")
print(f"Block length: {BLOCK_LENGTH} trading days")

for replicate in range(N_BOOTSTRAPS):

    sampled_indices = []
    dates_needed = n_dates

    while dates_needed > 0:
        start = int(rng.integers(0, n_dates))
        block_size = min(BLOCK_LENGTH, dates_needed)

        selected_dates = [
            dates[(start + offset) % n_dates]
            for offset in range(block_size)
        ]

        for date in selected_dates:
            sampled_indices.extend(date_groups[date].tolist())

        dates_needed -= block_size

    indices = np.asarray(sampled_indices, dtype=int)

    # Skip a replicate only if it contains no positive or negative class.
    if np.unique(y[indices]).size < 2:
        continue

    ap_values = {
        name: average_precision(indices, score)
        for name, score in scores.items()
    }

    for label, model_a, model_b in comparisons:
        bootstrap_rows.append({
            "Replicate": replicate + 1,
            "Comparison": label,
            "AP_Difference": ap_values[model_a] - ap_values[model_b]
        })

    if (replicate + 1) % 100 == 0:
        print(f"Completed {replicate + 1}/{N_BOOTSTRAPS}")

boot = pd.DataFrame(bootstrap_rows)

summary_rows = []

for label, group in boot.groupby("Comparison"):
    differences = group["AP_Difference"].to_numpy()

    lower, upper = np.percentile(differences, [2.5, 97.5])

    summary_rows.append({
        "Comparison": label,
        "Bootstrap_Replicates": len(differences),
        "Mean_AP_Difference": differences.mean(),
        "Median_AP_Difference": np.median(differences),
        "CI_2.5_Pct": lower,
        "CI_97.5_Pct": upper,
        "Bootstrap_Fraction_Difference_Positive": (
            differences > 0
        ).mean()
    })

summary = pd.DataFrame(summary_rows)

print("\n===== DATE-BLOCK BOOTSTRAP RESULTS =====")
print(summary.to_string(
    index=False,
    float_format=lambda x: f"{x:.6f}"
))

summary.to_csv(
    OUT / "date_block_bootstrap_summary_v2.csv",
    index=False
)

boot.to_csv(
    OUT / "date_block_bootstrap_replicates_v2.csv",
    index=False
)

print("\nSaved:")
print("date_block_bootstrap_summary_v2.csv")
print("date_block_bootstrap_replicates_v2.csv")
print("\nDate-block robustness analysis complete.")
