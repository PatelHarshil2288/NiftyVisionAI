from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed" / "modeling_dataset_v2.csv"
PRED = ROOT / "data" / "processed" / "event_risk_validation_predictions_v2.csv"

df = pd.read_csv(DATA, parse_dates=["Date"])
pred = pd.read_csv(PRED, parse_dates=["Date"])

pred["Year"] = pred["Date"].dt.year

print("\n===== EVENT-RISK YEARLY DIAGNOSTICS =====")

print("\nTraining event threshold:")
train = df[df["Split"] == "Train"]
threshold = train["Target_Return_5D"].abs().quantile(0.90)
print(round(threshold, 6))

print("\nYearly validation performance:")

rows = []

for year, group in pred.groupby("Year"):
    y = group["Event"].to_numpy()
    scores = group["Event_Probability"].to_numpy()

    prevalence = y.mean()
    k = max(1, int(np.ceil(len(group) * 0.10)))
    top_indices = np.argsort(-scores)[:k]
    top_precision = y[top_indices].mean()

    rows.append({
        "Year": year,
        "Observations": len(group),
        "Events": int(y.sum()),
        "Event_Rate": prevalence,
        "Average_Precision": (
            average_precision_score(y, scores)
            if len(np.unique(y)) > 1 else np.nan
        ),
        "ROC_AUC": (
            roc_auc_score(y, scores)
            if len(np.unique(y)) > 1 else np.nan
        ),
        "Top_10_Pct_Precision": top_precision,
        "Top_10_Pct_Lift": (
            top_precision / prevalence if prevalence > 0 else np.nan
        )
    })

yearly = pd.DataFrame(rows)
print(yearly.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

print("\n===== OVERALL VALIDATION EVENT DISTRIBUTION =====")
print("Total observations:", len(pred))
print("Actual events:", int(pred["Event"].sum()))
print("Actual event rate:", round(pred["Event"].mean(), 4))

print("\nDiagnostic complete. No files modified.")
