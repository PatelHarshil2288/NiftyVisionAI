from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed" / "modeling_dataset_v2.csv"
OUT = ROOT / "data" / "processed"

df = pd.read_csv(DATA, parse_dates=["Date"])
valid = df[df["Split"] == "Validation"].copy()

logistic = pd.read_csv(
    OUT / "event_risk_validation_predictions_v2.csv",
    parse_dates=["Date"]
)

forest = pd.read_csv(
    OUT / "random_forest_event_risk_validation_v2.csv",
    parse_dates=["Date"]
)

# Join by unique observation key.
pred = valid[["Date", "Symbol", "Daily_Return",
              "Volatility_21D", "Target_Return_5D"]].copy()

pred = pred.merge(
    logistic[["Date", "Symbol", "Event", "Event_Probability"]],
    on=["Date", "Symbol"],
    validate="one_to_one"
)

pred = pred.merge(
    forest[["Date", "Symbol", "Event_Probability"]],
    on=["Date", "Symbol"],
    suffixes=("_Logistic", "_Forest"),
    validate="one_to_one"
)

pred["Abs_Daily_Return"] = pred["Daily_Return"].abs()

scores = {
    "Logistic_Regression": pred["Event_Probability_Logistic"].to_numpy(),
    "Random_Forest": pred["Event_Probability_Forest"].to_numpy(),
    "21D_Volatility_Ranking": pred["Volatility_21D"].to_numpy(),
    "Absolute_Daily_Return_Ranking": pred["Abs_Daily_Return"].to_numpy()
}

y = pred["Event"].to_numpy()
base_rate = y.mean()

print("\n===== ML VS SIMPLE RISK BASELINES =====")
print("Validation observations:", len(pred))
print("Event prevalence:", round(base_rate, 4))

results = []

for name, score in scores.items():
    ap = average_precision_score(y, score)
    auc = roc_auc_score(y, score)

    row = {
        "Method": name,
        "Average_Precision": ap,
        "ROC_AUC": auc
    }

    for fraction in [0.05, 0.10, 0.20, 0.30]:
        k = max(1, int(np.ceil(len(pred) * fraction)))
        selected = np.argsort(-score)[:k]
        precision = y[selected].mean()
        row[f"Lift_Top_{int(fraction*100)}Pct"] = precision / base_rate

    results.append(row)

comparison = pd.DataFrame(results).sort_values(
    "Average_Precision", ascending=False
)

print("\nOverall comparison:")
print(comparison.to_string(
    index=False,
    float_format=lambda x: f"{x:.4f}"
))

comparison.to_csv(
    OUT / "event_risk_baseline_comparison_v2.csv",
    index=False
)

# Yearly average precision comparison.
pred["Year"] = pred["Date"].dt.year

print("\n===== YEARLY AVERAGE PRECISION =====")

yearly_rows = []

for year, group in pred.groupby("Year"):
    actual = group["Event"].to_numpy()
    row = {"Year": year, "Observations": len(group)}

    for name, column in [
        ("Logistic", "Event_Probability_Logistic"),
        ("Random_Forest", "Event_Probability_Forest"),
        ("21D_Volatility", "Volatility_21D"),
        ("Absolute_Daily_Return", "Abs_Daily_Return")
    ]:
        row[name + "_AP"] = average_precision_score(
            actual, group[column].to_numpy()
        )

    yearly_rows.append(row)

yearly = pd.DataFrame(yearly_rows)
print(yearly.to_string(
    index=False,
    float_format=lambda x: f"{x:.4f}"
))

yearly.to_csv(
    OUT / "event_risk_baseline_yearly_comparison_v2.csv",
    index=False
)

print("\nSaved overall comparison.")
print("Saved yearly comparison.")
print("Test set remains untouched.")
