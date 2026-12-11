from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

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

X_train = train[FEATURES + CATEGORICAL]
y_train = train[TARGET]

X_valid = valid[FEATURES + CATEGORICAL]
y_valid = valid[TARGET].to_numpy()

# Evaluation metrics.
def evaluate(name, actual, predicted):
    return {
        "Model": name,
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "R2": r2_score(actual, predicted),
        "Direction_Accuracy": np.mean(
            (actual > 0) == (predicted > 0)
        )
    }

results = []

# Benchmark 1: zero future return.
zero_predictions = np.zeros(len(valid))
results.append(evaluate("Zero_Return_Benchmark", y_valid, zero_predictions))

# Benchmark 2: training-set median return.
median_value = y_train.median()
median_predictions = np.full(len(valid), median_value)
results.append(evaluate("Training_Median_Benchmark", y_valid, median_predictions))

# Preprocessing: scale numeric variables and one-hot encode stock identity.
preprocessor = ColumnTransformer([
    ("numeric", StandardScaler(), FEATURES),
    ("stock", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)
])

# Ridge regression: choose alpha using validation performance.
best_model = None
best_alpha = None
best_mae = float("inf")
best_predictions = None

for alpha in [0.1, 1.0, 10.0, 100.0]:
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", Ridge(alpha=alpha))
    ])

    model.fit(X_train, y_train)
    predictions = model.predict(X_valid)

    mae = mean_absolute_error(y_valid, predictions)

    results.append(evaluate(f"Ridge_alpha_{alpha}", y_valid, predictions))

    if mae < best_mae:
        best_mae = mae
        best_alpha = alpha
        best_model = model
        best_predictions = predictions

metrics = pd.DataFrame(results)
metrics = metrics.sort_values("MAE")

metrics_path = OUT / "ridge_baseline_metrics_v2.csv"
predictions_path = OUT / "ridge_baseline_validation_predictions_v2.csv"

metrics.to_csv(metrics_path, index=False)

prediction_output = valid[["Date", "Symbol", TARGET]].copy()
prediction_output["Predicted_Return_5D"] = best_predictions
prediction_output.to_csv(predictions_path, index=False)

print("\n===== RIDGE REGRESSION BASELINE =====")
print("Training rows:", len(train))
print("Validation rows:", len(valid))
print("Test rows used: 0")
print("Selected Ridge alpha:", best_alpha)

print("\nValidation comparison:")
print(metrics.to_string(index=False))

print("\nBest Ridge vs zero-return benchmark:")
zero_mae = metrics.loc[
    metrics["Model"] == "Zero_Return_Benchmark", "MAE"
].iloc[0]

print("Ridge MAE:", round(best_mae, 6))
print("Zero benchmark MAE:", round(zero_mae, 6))
print("MAE improvement (%):", round(
    (zero_mae - best_mae) / zero_mae * 100, 2
))

print("\nSaved metrics:", metrics_path)
print("Saved validation predictions:", predictions_path)
print("\nBaseline experiment complete. Test set untouched.")
