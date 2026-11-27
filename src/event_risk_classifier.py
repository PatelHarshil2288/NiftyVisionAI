import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

df = pd.read_csv("data/processed/ml_dataset.csv")

train = df[df["Split"] == "Train"].copy()
valid = df[df["Split"] == "Validation"].copy()

threshold = train["Target_Return_5D"].abs().quantile(0.90)

train["Event"] = (
    train["Target_Return_5D"].abs() >= threshold
).astype(int)

valid["Event"] = (
    valid["Target_Return_5D"].abs() >= threshold
).astype(int)

for frame in (train, valid):
    frame["Close_to_Open"] = frame["Close"] / frame["Open"] - 1
    frame["High_to_Close"] = frame["High"] / frame["Close"] - 1
    frame["Close_to_Low"] = frame["Close"] / frame["Low"] - 1
    frame["VWAP_to_Close"] = frame["VWAP"] / frame["Close"] - 1
    frame["Log_Volume"] = np.log1p(frame["Volume"].clip(lower=0))
    frame["Log_Turnover"] = np.log1p(frame["Turnover"].clip(lower=0))

numeric_features = [
    "Daily_Return",
    "Log_Return",
    "Volatility_21D",
    "Volatility_21D_Annualized",
    "Close_to_Open",
    "High_to_Close",
    "Close_to_Low",
    "VWAP_to_Close",
    "Log_Volume",
    "Log_Turnover",
]

categorical_features = ["Symbol"]

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore")),
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features),
])

model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=42,
    )),
])

X_train = train[numeric_features + categorical_features]
X_valid = valid[numeric_features + categorical_features]

y_train = train["Event"]
y_valid = valid["Event"]

model.fit(X_train, y_train)

probabilities = model.predict_proba(X_valid)[:, 1]
predictions = (probabilities >= 0.5).astype(int)

print(f"Training threshold: {threshold:.4%}")
print(f"Train event rate: {y_train.mean():.2%}")
print(f"Validation event rate: {y_valid.mean():.2%}")
print()
print("VALIDATION RESULTS")
print(f"Average precision: {average_precision_score(y_valid, probabilities):.4f}")
print(f"Baseline average precision: {y_valid.mean():.4f}")
print(f"ROC-AUC: {roc_auc_score(y_valid, probabilities):.4f}")
print(f"Balanced accuracy: {balanced_accuracy_score(y_valid, predictions):.4f}")
print(f"Precision: {precision_score(y_valid, predictions, zero_division=0):.4f}")
print(f"Recall: {recall_score(y_valid, predictions, zero_division=0):.4f}")
print(f"F1: {f1_score(y_valid, predictions, zero_division=0):.4f}")

print()
print("RISK RANKING ANALYSIS")
overall_rate = y_valid.mean()

for fraction in [0.05, 0.10, 0.20, 0.30]:
    count = max(1, int(len(valid) * fraction))
    top_indices = np.argsort(probabilities)[-count:]
    selected_rate = y_valid.iloc[top_indices].mean()
    event_capture = y_valid.iloc[top_indices].sum() / y_valid.sum()

    print(
        f"Top {fraction:.0%}: "
        f"event rate={selected_rate:.2%}, "
        f"lift={selected_rate / overall_rate:.2f}x, "
        f"events captured={event_capture:.2%}"
    )

print(f"Overall validation event rate: {overall_rate:.2%}")
from pathlib import Path
import json

output_dir = Path("data/processed")
output_dir.mkdir(parents=True, exist_ok=True)

class_predictions = predictions.copy()

# Save validation predictions and risk ranks
predictions = valid[
    ["Date", "Symbol", "Target_Date", "Target_Return_5D", "Event"]
].copy()

predictions["Predicted_Event_Probability"] = probabilities
predictions["Risk_Rank_Percentile"] = (
    pd.Series(probabilities, index=valid.index).rank(pct=True).values
)

predictions.to_csv(
    output_dir / "event_risk_validation_predictions.csv",
    index=False,
)

# Save risk-ranking concentration results
overall_rate = y_valid.mean()
ranking_results = []

for fraction in [0.05, 0.10, 0.20, 0.30]:
    count = max(1, int(len(valid) * fraction))
    top_indices = np.argsort(probabilities)[-count:]
    selected_rate = y_valid.iloc[top_indices].mean()
    event_capture = y_valid.iloc[top_indices].sum() / y_valid.sum()

    ranking_results.append({
        "Top_Fraction": fraction,
        "Event_Rate": selected_rate,
        "Lift": selected_rate / overall_rate,
        "Events_Captured": event_capture,
        "Selected_Rows": count,
    })

pd.DataFrame(ranking_results).to_csv(
    output_dir / "event_risk_validation_ranking.csv",
    index=False,
)

# Save model evaluation summary
summary = {
    "training_event_threshold": float(threshold),
    "train_event_rate": float(y_train.mean()),
    "validation_event_rate": float(y_valid.mean()),
    "average_precision": float(average_precision_score(y_valid, probabilities)),
    "baseline_average_precision": float(y_valid.mean()),
    "roc_auc": float(roc_auc_score(y_valid, probabilities)),
    "balanced_accuracy_at_0_5": float(
        balanced_accuracy_score(y_valid, class_predictions)
    ),
}

with open(output_dir / "event_risk_validation_metrics.json", "w") as f:
    json.dump(summary, f, indent=2)

print()
print("Saved validation artifacts:")
print(output_dir / "event_risk_validation_predictions.csv")
print(output_dir / "event_risk_validation_ranking.csv")
print(output_dir / "event_risk_validation_metrics.json")
from pathlib import Path
import json

output_dir = Path("data/processed")
output_dir.mkdir(parents=True, exist_ok=True)
