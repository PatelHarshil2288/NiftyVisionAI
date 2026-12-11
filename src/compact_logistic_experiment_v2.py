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

FULL_FEATURES = [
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

COMPACT_FEATURES = [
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

threshold = train["Target_Return_5D"].abs().quantile(0.90)

y_train = (
    train["Target_Return_5D"].abs() >= threshold
).astype(int)

y_valid = (
    valid["Target_Return_5D"].abs() >= threshold
).astype(int).to_numpy()

experiments = {
    "Full_Logistic_9_Features": FULL_FEATURES,
    "Compact_Logistic_7_Features": COMPACT_FEATURES
}

results = []
predictions = {}

for name, features in experiments.items():

    preprocessor = ColumnTransformer([
        ("numeric", StandardScaler(), features),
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

    print("\nTraining:", name)

    model.fit(train[features + ["Symbol"]], y_train)

    probability = model.predict_proba(
        valid[features + ["Symbol"]]
    )[:, 1]

    predictions[name] = probability

    row = {
        "Model": name,
        "Feature_Count": len(features),
        "Average_Precision": average_precision_score(
            y_valid, probability
        ),
        "ROC_AUC": roc_auc_score(y_valid, probability)
    }

    for fraction in [0.05, 0.10, 0.20, 0.30]:
        k = max(1, int(np.ceil(len(valid) * fraction)))
        selected = np.argsort(-probability)[:k]
        precision = y_valid[selected].mean()

        row[f"Top_{int(fraction * 100)}Pct_Lift"] = (
            precision / y_valid.mean()
        )

    results.append(row)

comparison = pd.DataFrame(results)

print("\n===== FULL VS COMPACT LOGISTIC =====")
print(comparison.to_string(
    index=False,
    float_format=lambda x: f"{x:.4f}"
))

# Yearly comparison.
valid_years = valid["Date"].dt.year.to_numpy()
yearly_rows = []

for year in sorted(np.unique(valid_years)):
    mask = valid_years == year
    actual = y_valid[mask]

    row = {
        "Year": year,
        "Observations": int(mask.sum()),
        "Events": int(actual.sum())
    }

    for name, probability in predictions.items():
        row[name + "_AP"] = average_precision_score(
            actual, probability[mask]
        )

    yearly_rows.append(row)

yearly = pd.DataFrame(yearly_rows)

print("\n===== YEARLY COMPARISON =====")
print(yearly.to_string(
    index=False,
    float_format=lambda x: f"{x:.4f}"
))

comparison.to_csv(
    OUT / "compact_logistic_comparison_v2.csv",
    index=False
)

yearly.to_csv(
    OUT / "compact_logistic_yearly_v2.csv",
    index=False
)

output = valid[
    ["Date", "Symbol", "Target_Return_5D"]
].copy()

output["Event"] = y_valid

for name, probability in predictions.items():
    output[name + "_Probability"] = probability

output.to_csv(
    OUT / "compact_logistic_predictions_v2.csv",
    index=False
)

print("\nSaved comparison, yearly results and predictions.")
print("Test observations used: 0")
print("Compact feature experiment complete.")
