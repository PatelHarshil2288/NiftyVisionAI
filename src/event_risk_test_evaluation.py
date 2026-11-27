import json
from pathlib import Path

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

# Load the prepared dataset
df = pd.read_csv("data/processed/ml_dataset.csv")

train = df[df["Split"] == "Train"].copy()
valid = df[df["Split"] == "Validation"].copy()
test = df[df["Split"] == "Test"].copy()

# Keep the event threshold based on TRAIN ONLY
threshold = train["Target_Return_5D"].abs().quantile(0.90)

for frame in (train, valid, test):
    frame["Event"] = (
        frame["Target_Return_5D"].abs() >= threshold
    ).astype(int)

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
feature_columns = numeric_features + categorical_features

# Final model: fit on Train + Validation after model selection
train_valid = pd.concat([train, valid], ignore_index=True)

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

X_train_valid = train_valid[feature_columns]
y_train_valid = train_valid["Event"]

X_test = test[feature_columns]
y_test = test["Event"]

model.fit(X_train_valid, y_train_valid)

probabilities = model.predict_proba(X_test)[:, 1]
class_predictions = (probabilities >= 0.5).astype(int)

# Final test metrics
average_precision = average_precision_score(y_test, probabilities)
roc_auc = roc_auc_score(y_test, probabilities)
balanced_accuracy = balanced_accuracy_score(y_test, class_predictions)
precision = precision_score(y_test, class_predictions, zero_division=0)
recall = recall_score(y_test, class_predictions, zero_division=0)
f1 = f1_score(y_test, class_predictions, zero_division=0)

print("FINAL TEST RESULTS")
print(f"Training-only event threshold: {threshold:.4%}")
print(f"Train + Validation rows: {len(train_valid):,}")
print(f"Test rows: {len(test):,}")
print(f"Test event rate: {y_test.mean():.4%}")
print(f"Baseline average precision: {y_test.mean():.4f}")
print(f"Average precision: {average_precision:.4f}")
print(f"ROC-AUC: {roc_auc:.4f}")
print(f"Balanced accuracy: {balanced_accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1: {f1:.4f}")

# Evaluate risk-ranking concentration
overall_rate = y_test.mean()
ranking_results = []

print("\nTEST RISK RANKING")

for fraction in [0.05, 0.10, 0.20, 0.30]:
    count = max(1, int(len(test) * fraction))
    top_indices = np.argsort(probabilities)[-count:]

    selected_rate = y_test.iloc[top_indices].mean()
    event_capture = (
        y_test.iloc[top_indices].sum() / y_test.sum()
        if y_test.sum() > 0
        else 0.0
    )

    lift = selected_rate / overall_rate if overall_rate > 0 else 0.0

    print(
        f"Top {fraction:.0%}: "
        f"event rate={selected_rate:.2%}, "
        f"lift={lift:.2f}x, "
        f"events captured={event_capture:.2%}"
    )

    ranking_results.append({
        "Top_Fraction": fraction,
        "Event_Rate": float(selected_rate),
        "Lift": float(lift),
        "Events_Captured": float(event_capture),
        "Selected_Rows": count,
    })

# Save test artifacts
output_dir = Path("data/processed")
output_dir.mkdir(parents=True, exist_ok=True)

test_predictions = test[
    ["Date", "Symbol", "Target_Date", "Target_Return_5D", "Event"]
].copy()

test_predictions["Predicted_Event_Probability"] = probabilities
test_predictions["Risk_Rank_Percentile"] = (
    pd.Series(probabilities, index=test.index).rank(pct=True).values
)

test_predictions.to_csv(
    output_dir / "event_risk_test_predictions.csv",
    index=False,
)

pd.DataFrame(ranking_results).to_csv(
    output_dir / "event_risk_test_ranking.csv",
    index=False,
)

metrics = {
    "training_event_threshold": float(threshold),
    "train_event_rate": float(train["Event"].mean()),
    "validation_event_rate": float(valid["Event"].mean()),
    "test_event_rate": float(y_test.mean()),
    "train_validation_rows": int(len(train_valid)),
    "test_rows": int(len(test)),
    "average_precision": float(average_precision),
    "baseline_average_precision": float(y_test.mean()),
    "roc_auc": float(roc_auc),
    "balanced_accuracy_at_0_5": float(balanced_accuracy),
    "precision_at_0_5": float(precision),
    "recall_at_0_5": float(recall),
    "f1_at_0_5": float(f1),
}

with open(
    output_dir / "event_risk_test_metrics.json",
    "w",
    encoding="utf-8",
) as f:
    json.dump(metrics, f, indent=2)

print("\nSaved final test artifacts:")
print(output_dir / "event_risk_test_predictions.csv")
print(output_dir / "event_risk_test_ranking.csv")
print(output_dir / "event_risk_test_metrics.json")