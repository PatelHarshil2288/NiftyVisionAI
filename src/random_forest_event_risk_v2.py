from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed" / "modeling_dataset_v2.csv"
OUT = ROOT / "data" / "processed"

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

df = pd.read_csv(DATA, parse_dates=["Date"])

train = df[df["Split"] == "Train"].copy()
valid = df[df["Split"] == "Validation"].copy()

threshold = train["Target_Return_5D"].abs().quantile(0.90)

train["Event"] = (train["Target_Return_5D"].abs() >= threshold).astype(int)
valid["Event"] = (valid["Target_Return_5D"].abs() >= threshold).astype(int)

X_train = train[FEATURES + ["Symbol"]]
y_train = train["Event"]

X_valid = valid[FEATURES + ["Symbol"]]
y_valid = valid["Event"].to_numpy()

preprocessor = ColumnTransformer([
    ("stock", OneHotEncoder(handle_unknown="ignore"), ["Symbol"]),
    ("numeric", "passthrough", FEATURES)
])

model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=300,
        max_depth=8,
        min_samples_leaf=100,
        max_features=0.8,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    ))
])

print("Training Random Forest...")
model.fit(X_train, y_train)

probabilities = model.predict_proba(X_valid)[:, 1]

ap = average_precision_score(y_valid, probabilities)
auc = roc_auc_score(y_valid, probabilities)

print("\n===== RANDOM FOREST EVENT-RISK RESULTS =====")
print("Training rows:", len(train))
print("Validation rows:", len(valid))
print("Test rows used: 0")
print("Event threshold:", round(threshold, 6))
print("Validation prevalence:", round(y_valid.mean(), 4))
print("Average Precision:", round(ap, 4))
print("ROC-AUC:", round(auc, 4))

print("\n===== RISK RANKING =====")

order = np.argsort(-probabilities)
base_rate = y_valid.mean()

for fraction in [0.05, 0.10, 0.20, 0.30]:
    k = max(1, int(np.ceil(len(valid) * fraction)))
    selected = order[:k]
    precision = y_valid[selected].mean()
    lift = precision / base_rate

    print(
        f"Top {fraction:.0%}: "
        f"precision={precision:.4f}, lift={lift:.2f}x, "
        f"events={int(y_valid[selected].sum())}"
    )

valid_output = valid[
    ["Date", "Symbol", "Target_Return_5D", "Event"]
].copy()

valid_output["Event_Probability"] = probabilities
valid_output["Year"] = valid_output["Date"].dt.year

print("\n===== YEARLY PERFORMANCE =====")

yearly_results = []

for year, group in valid_output.groupby("Year"):
    y = group["Event"].to_numpy()
    scores = group["Event_Probability"].to_numpy()

    k = max(1, int(np.ceil(len(group) * 0.10)))
    top = np.argsort(-scores)[:k]
    prevalence = y.mean()
    top_precision = y[top].mean()

    yearly_results.append({
        "Year": year,
        "Observations": len(group),
        "Events": int(y.sum()),
        "Event_Rate": prevalence,
        "Average_Precision": average_precision_score(y, scores),
        "ROC_AUC": roc_auc_score(y, scores),
        "Top_10_Lift": top_precision / prevalence
    })

yearly = pd.DataFrame(yearly_results)

print(yearly.to_string(
    index=False,
    float_format=lambda x: f"{x:.4f}"
))

prediction_path = OUT / "random_forest_event_risk_validation_v2.csv"
metrics_path = OUT / "random_forest_event_risk_metrics_v2.csv"
yearly_path = OUT / "random_forest_event_risk_yearly_v2.csv"

valid_output.to_csv(prediction_path, index=False)

pd.DataFrame([{
    "Event_Threshold": threshold,
    "Validation_Prevalence": base_rate,
    "Average_Precision": ap,
    "ROC_AUC": auc
}]).to_csv(metrics_path, index=False)

yearly.to_csv(yearly_path, index=False)

print("\nSaved predictions:", prediction_path)
print("Saved metrics:", metrics_path)
print("Saved yearly results:", yearly_path)
print("\nRandom Forest experiment complete. Test set untouched.")
