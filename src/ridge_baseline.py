from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA_PATH = Path("data/processed/ml_dataset.csv")

NUMERIC_FEATURES = [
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

CATEGORICAL_FEATURES = ["Symbol"]
TARGET = "Target_Return_5D"


def make_features(df):
    """Create features using information available at the feature date."""
    data = df.copy()

    data["Close_to_Open"] = data["Close"] / data["Open"] - 1
    data["High_to_Close"] = data["High"] / data["Close"] - 1
    data["Close_to_Low"] = data["Close"] / data["Low"] - 1
    data["VWAP_to_Close"] = data["VWAP"] / data["Close"] - 1

    data["Log_Volume"] = np.log1p(data["Volume"])
    data["Log_Turnover"] = np.log1p(data["Turnover"])

    return data


def regression_metrics(y_true, y_pred):
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "R2": r2_score(y_true, y_pred),
        "Direction_Accuracy": np.mean(np.sign(y_true) == np.sign(y_pred)),
    }


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    df = make_features(df)

    train = df[df["Split"] == "Train"].copy()
    validation = df[df["Split"] == "Validation"].copy()

    if train.empty or validation.empty:
        raise ValueError("Train or validation split is empty.")

    X_train = train[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y_train = train[TARGET]

    X_validation = validation[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y_validation = validation[TARGET]

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )

    results = []
    best_model = None
    best_alpha = None
    best_mae = float("inf")

    for alpha in [0.1, 1.0, 10.0, 100.0]:
        model = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("ridge", Ridge(alpha=alpha)),
            ]
        )

        model.fit(X_train, y_train)
        predictions = model.predict(X_validation)
        metrics = regression_metrics(y_validation, predictions)

        results.append((alpha, metrics))

        if metrics["MAE"] < best_mae:
            best_mae = metrics["MAE"]
            best_model = model
            best_alpha = alpha

    baseline_prediction = np.full(
        len(y_validation), y_train.median(), dtype=float
    )
    baseline_metrics = regression_metrics(
        y_validation, baseline_prediction
    )

    print("\nValidation results by Ridge alpha")
    print("-" * 72)
    for alpha, metrics in results:
        print(
            f"alpha={alpha:>6} | "
            f"MAE={metrics['MAE']:.6f} | "
            f"RMSE={metrics['RMSE']:.6f} | "
            f"R2={metrics['R2']:.6f} | "
            f"Direction={metrics['Direction_Accuracy']:.4%}"
        )

    print("\nTrain-median baseline on validation")
    print("-" * 72)
    for name, value in baseline_metrics.items():
        print(f"{name}: {value:.6f}")

    print("\nBest Ridge model")
    print("-" * 72)
    print(f"Selected alpha: {best_alpha}")
    print(f"Validation MAE: {best_mae:.6f}")
    print(
        "Validation MAE improvement vs baseline: "
        f"{baseline_metrics['MAE'] - best_mae:.6f}"
    )

    # Save validation predictions for per-symbol error analysis.
    validation_output = validation[["Date", "Symbol", TARGET]].copy()
    validation_output["Global_Median_Prediction"] = y_train.median()
    validation_output["Ridge_Prediction"] = best_model.predict(X_validation)

    output_path = Path("data/processed/ridge_validation_predictions.csv")
    validation_output.to_csv(output_path, index=False)
    print(f"\\nSaved validation predictions: {output_path}")
    print(f"Prediction rows: {len(validation_output):,}")

    print("\nNote: The test split was not used or evaluated.")


if __name__ == "__main__":
    main()

