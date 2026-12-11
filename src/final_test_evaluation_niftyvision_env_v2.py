from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed" / "modeling_dataset_v2.csv"
OUT = ROOT / "data" / "processed"

FEATURES = [
    "Daily_Return",
    "Volatility_21D",
    "Open_to_PrevClose",
    "High_to_PrevClose",
    "Low_to_PrevClose",
    "Close_to_Open",
    "VWAP_to_Close"
]

df = pd.read_csv(DATA, parse_dates=["Date"])

train = df[df["Split"] == "Train"].copy()
valid = df[df["Split"] == "Validation"].copy()
test = df[df["Split"] == "Test"].copy()

if train.empty or valid.empty or test.empty:
    raise ValueError("Train, Validation or Test split is empty.")

# Freeze the event definition using TRAIN only.
threshold = train["Target_Return_5D"].abs().quantile(0.90)

fit_data = pd.concat([train, valid], ignore_index=True)

y_fit = (
    fit_data["Target_Return_5D"].abs() >= threshold
).astype(int)

y_test = (
    test["Target_Return_5D"].abs() >= threshold
).astype(int).to_numpy()

preprocessor = ColumnTransformer([
    ("numeric", StandardScaler(), FEATURES),
    ("stock", OneHotEncoder(handle_unknown="ignore"), ["Symbol"])
])

model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=42
    ))
])

print("Training compact Logistic Regression on Train + Validation...")
model.fit(fit_data[FEATURES + ["Symbol"]], y_fit)

probability = model.predict_proba(
    test[FEATURES + ["Symbol"]]
)[:, 1]

# Benchmark rankings. Higher values indicate greater risk.
rankings = {
    "Compact_Logistic": probability,
    "Volatility_21D": test["Volatility_21D"].to_numpy(),
    "Absolute_Daily_Return": test["Daily_Return"].abs().to_numpy()
}

baseline_rate = y_test.mean()
results = []

for name, score in rankings.items():
    row = {
        "Model": name,
        "Observations": len(test),
        "Events": int(y_test.sum()),
        "Event_Rate": baseline_rate,
        "Average_Precision": average_precision_score(y_test, score),
        "ROC_AUC": roc_auc_score(y_test, score)
    }

    for fraction in [0.05, 0.10, 0.20, 0.30]:
        k = max(1, int(np.ceil(len(test) * fraction)))
        selected = np.argsort(-score)[:k]
        precision = y_test[selected].mean()
        row[f"Top_{int(fraction * 100)}Pct_Precision"] = precision
        row[f"Top_{int(fraction * 100)}Pct_Lift"] = (
            precision / baseline_rate
        )

    results.append(row)

comparison = pd.DataFrame(results)

print("\n===== FINAL TEST COMPARISON =====")
print(comparison.to_string(
    index=False,
    float_format=lambda x: f"{x:.4f}"
))

# Year-wise performance.
test_years = test["Date"].dt.year.to_numpy()
yearly_rows = []

for year in sorted(np.unique(test_years)):
    mask = test_years == year
    actual = y_test[mask]

    row = {
        "Year": int(year),
        "Observations": int(mask.sum()),
        "Events": int(actual.sum()),
        "Event_Rate": float(actual.mean())
    }

    for name, score in rankings.items():
        row[name + "_AP"] = average_precision_score(
            actual, score[mask]
        )

    yearly_rows.append(row)

yearly = pd.DataFrame(yearly_rows)

print("\n===== YEARLY TEST PERFORMANCE =====")
print(yearly.to_string(
    index=False,
    float_format=lambda x: f"{x:.4f}"
))

# Save test predictions and evaluation results.
output = test[
    ["Date", "Symbol", "Target_Return_5D"]
].copy()

output["Event"] = y_test
output["Compact_Logistic_Probability"] = probability
output["Volatility_21D_Rank_Score"] = rankings["Volatility_21D"]
output["Absolute_Daily_Return_Rank_Score"] = rankings["Absolute_Daily_Return"]

comparison.to_csv(
    OUT / "final_test_comparison_niftyvision_env_v2.csv", index=False
)

yearly.to_csv(
    OUT / "final_test_yearly_niftyvision_env_v2.csv", index=False
)

output.to_csv(
    OUT / "final_test_predictions_niftyvision_env_v2.csv", index=False
)

print("\n===== EVALUATION DETAILS =====")
print(f"Training rows: {len(train):,}")
print(f"Validation rows: {len(valid):,}")
print(f"Model fitting rows: {len(fit_data):,}")
print(f"Test rows: {len(test):,}")
print(f"Fixed event threshold: {threshold:.6f}")
print(f"Test date range: {test['Date'].min().date()} to {test['Date'].max().date()}")
print("Test observations used for model fitting: 0")
print("Saved final test comparison, yearly results and predictions.")

