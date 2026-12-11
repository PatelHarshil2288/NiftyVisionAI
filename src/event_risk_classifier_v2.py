from pathlib import Path
import math
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

ROOT = Path(__file__).resolve().parent.parent
INPUT = ROOT / "data" / "processed" / "modeling_dataset_v2.csv"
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

CATEGORICAL = ["Symbol"]
TARGET = "Target_Return_5D"

df = pd.read_csv(INPUT)

train = df[df["Split"] == "Train"].copy()
valid = df[df["Split"] == "Validation"].copy()

# Define unusually large future movements using TRAINING data only.
event_threshold = train[TARGET].abs().quantile(0.90)

train["Event"] = (train[TARGET].abs() >= event_threshold).astype(int)
valid["Event"] = (valid[TARGET].abs() >= event_threshold).astype(int)

X_train = train[FEATURES + CATEGORICAL]
y_train = train["Event"]

X_valid = valid[FEATURES + CATEGORICAL]
y_valid = valid["Event"].to_numpy()

preprocessor = ColumnTransformer([
    ("numeric", StandardScaler(), FEATURES),
    ("stock", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)
])

model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=42
    ))
])

model.fit(X_train, y_train)

probabilities = model.predict_proba(X_valid)[:, 1]
predictions = (probabilities >= 0.5).astype(int)

# Ranking performance and classification performance.
average_precision = average_precision_score(y_valid, probabilities)
roc_auc = roc_auc_score(y_valid, probabilities)

print("\n===== EVENT-RISK CLASSIFICATION V2 =====")
print("Training observations:", len(train))
print("Validation observations:", len(valid))
print("Test observations used: 0")

print("\nEvent definition:")
print("Training-derived absolute return threshold:",
      round(event_threshold, 6))
print("Training event prevalence:", round(y_train.mean(), 4))
print("Validation event prevalence:", round(y_valid.mean(), 4))

print("\nValidation metrics:")
print("Average Precision:", round(average_precision, 4))
print("ROC-AUC:", round(roc_auc, 4))
print("Balanced Accuracy:", round(
    balanced_accuracy_score(y_valid, predictions), 4
))
print("Precision:", round(precision_score(
    y_valid, predictions, zero_division=0
), 4))
print("Recall:", round(recall_score(
    y_valid, predictions, zero_division=0
), 4))
print("F1:", round(f1_score(
    y_valid, predictions, zero_division=0
), 4))

# Measure whether high-risk rankings concentrate actual events.
print("\n===== RISK RANKING / LIFT =====")
order = np.argsort(-probabilities)
base_rate = y_valid.mean()

for fraction in [0.05, 0.10, 0.20, 0.30]:
    k = max(1, math.ceil(len(valid) * fraction))
    selected = order[:k]
    precision_at_k = y_valid[selected].mean()
    lift = precision_at_k / base_rate if base_rate > 0 else np.nan

    print(
        f"Top {fraction:.0%}: "
        f"events captured={y_valid[selected].sum()}, "
        f"precision={precision_at_k:.4f}, "
        f"lift={lift:.2f}x"
    )

# Save validation predictions for later analysis.
output = valid[["Date", "Symbol", TARGET, "Event"]].copy()
output["Event_Probability"] = probabilities
output["Predicted_Event"] = predictions

prediction_path = OUT / "event_risk_validation_predictions_v2.csv"
output.to_csv(prediction_path, index=False)

metrics_path = OUT / "event_risk_validation_metrics_v2.csv"

pd.DataFrame([{
    "Event_Threshold": event_threshold,
    "Train_Prevalence": y_train.mean(),
    "Validation_Prevalence": base_rate,
    "Average_Precision": average_precision,
    "ROC_AUC": roc_auc,
    "Balanced_Accuracy": balanced_accuracy_score(y_valid, predictions),
    "Precision": precision_score(y_valid, predictions, zero_division=0),
    "Recall": recall_score(y_valid, predictions, zero_division=0),
    "F1": f1_score(y_valid, predictions, zero_division=0)
}]).to_csv(metrics_path, index=False)

print("\nSaved predictions:", prediction_path)
print("Saved metrics:", metrics_path)
print("\nEvent-risk baseline complete. Test set untouched.")
