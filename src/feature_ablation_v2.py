from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed" / "modeling_dataset_v2.csv"
OUT = ROOT / "data" / "processed"

VOLATILITY_FEATURES = [
    "Volatility_21D"
]

PRICE_ACTION_FEATURES = [
    "Daily_Return",
    "Log_Return",
    "Open_to_PrevClose",
    "High_to_PrevClose",
    "Low_to_PrevClose",
    "Close_to_Open",
    "VWAP_to_Close"
]

FULL_FEATURES = VOLATILITY_FEATURES + [
    "Volatility_21D_Annualized"
] + PRICE_ACTION_FEATURES

df = pd.read_csv(DATA, parse_dates=["Date"])

train = df[df["Split"] == "Train"].copy()
valid = df[df["Split"] == "Validation"].copy()

# One consistent event definition, calculated from training data only.
threshold = train["Target_Return_5D"].abs().quantile(0.90)

train["Event"] = (
    train["Target_Return_5D"].abs() >= threshold
).astype(int)

valid["Event"] = (
    valid["Target_Return_5D"].abs() >= threshold
).astype(int)

y_train = train["Event"].to_numpy()
y_valid = valid["Event"].to_numpy()

experiments = {
    "A_Volatility_Only": {
        "features": VOLATILITY_FEATURES,
        "model": "Logistic"
    },
    "B_Price_Action_Only": {
        "features": PRICE_ACTION_FEATURES,
        "model": "Logistic"
    },
    "C_Full_Logistic": {
        "features": FULL_FEATURES,
        "model": "Logistic"
    },
    "D_Full_Random_Forest": {
        "features": FULL_FEATURES,
        "model": "RandomForest"
    }
}

predictions = {}
results = []

for name, config in experiments.items():

    features = config["features"]
    model_type = config["model"]

    X_train = train[features + ["Symbol"]]
    X_valid = valid[features + ["Symbol"]]

    preprocessor = ColumnTransformer([
        ("numeric", StandardScaler(), features),
        ("stock", OneHotEncoder(handle_unknown="ignore"), ["Symbol"])
    ])

    if model_type == "Logistic":
        estimator = LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=42
        )
    else:
        estimator = RandomForestClassifier(
            n_estimators=300,
            max_depth=8,
            min_samples_leaf=100,
            max_features=0.8,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1
        )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", estimator)
    ])

    print(f"\nTraining: {name}")
    pipeline.fit(X_train, y_train)

    probability = pipeline.predict_proba(X_valid)[:, 1]
    predictions[name] = probability

    ap = average_precision_score(y_valid, probability)
    auc = roc_auc_score(y_valid, probability)

    k = max(1, int(np.ceil(len(valid) * 0.10)))
    top_indices = np.argsort(-probability)[:k]
    top_precision = y_valid[top_indices].mean()

    results.append({
        "Experiment": name,
        "Feature_Count": len(features),
        "Average_Precision": ap,
        "ROC_AUC": auc,
        "Top_10_Pct_Precision": top_precision,
        "Top_10_Pct_Lift": top_precision / y_valid.mean()
    })

comparison = pd.DataFrame(results).sort_values(
    "Average_Precision",
    ascending=False
)

print("\n===== FEATURE ABLATION: OVERALL RESULTS =====")
print(comparison.to_string(
    index=False,
    float_format=lambda x: f"{x:.4f}"
))

# Year-by-year comparison.
yearly_rows = []

for year, group in valid.groupby(valid["Date"].dt.year):

    indices = group.index
    positions = valid.index.get_indexer(indices)
    actual = group["Event"].to_numpy()

    row = {
        "Year": year,
        "Observations": len(group),
        "Events": int(actual.sum())
    }

    for name, probability in predictions.items():
        scores = probability[positions]
        row[name + "_AP"] = average_precision_score(actual, scores)

    yearly_rows.append(row)

yearly = pd.DataFrame(yearly_rows)

print("\n===== FEATURE ABLATION: YEARLY RESULTS =====")
print(yearly.to_string(
    index=False,
    float_format=lambda x: f"{x:.4f}"
))

# Save outputs separately.
comparison.to_csv(
    OUT / "feature_ablation_metrics_v2.csv",
    index=False
)

yearly.to_csv(
    OUT / "feature_ablation_yearly_v2.csv",
    index=False
)

prediction_output = valid[
    ["Date", "Symbol", "Target_Return_5D", "Event"]
].copy()

for name, probability in predictions.items():
    prediction_output[name + "_Probability"] = probability

prediction_output.to_csv(
    OUT / "feature_ablation_validation_predictions_v2.csv",
    index=False
)

print("\nSaved overall metrics.")
print("Saved yearly metrics.")
print("Saved validation predictions.")
print("Test set used: 0")
print("\nFeature ablation experiment complete.")
