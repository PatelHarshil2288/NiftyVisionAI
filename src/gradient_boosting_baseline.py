from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import HistGradientBoostingRegressor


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
    data = df.copy()

    data["Close_to_Open"] = data["Close"] / data["Open"] - 1
    data["High_to_Close"] = data["High"] / data["Close"] - 1
    data["Close_to_Low"] = data["Close"] / data["Low"] - 1
    data["VWAP_to_Close"] = data["VWAP"] / data["Close"] - 1

    data["Log_Volume"] = np.log1p(data["Volume"])
    data["Log_Turnover"] = np.log1p(data["Turnover"])

    return data


def metrics(y_true, y_pred):
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "R2": r2_score(y_true, y_pred),
        "Direction_Accuracy": np.mean(
            np.sign(y_true) == np.sign(y_pred)
        ),
    }


def main():
    df = make_features(pd.read_csv(DATA_PATH))

    train = df[df["Split"] == "Train"].copy()
    validation = df[df["Split"] == "Validation"].copy()

    X_train = train[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y_train = train[TARGET]

    X_validation = validation[
        NUMERIC_FEATURES + CATEGORICAL_FEATURES
    ]
    y_validation = validation[TARGET]

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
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
        ],
        sparse_threshold=0.0,
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "gradient_boosting",
                HistGradientBoostingRegressor(
                    max_iter=100,
                    learning_rate=0.05,
                    max_leaf_nodes=15,
                    min_samples_leaf=100,
                    l2_regularization=1.0,
                    random_state=42,
                ),
            ),
        ]
    )

    print("Training HistGradientBoosting...")
    model.fit(X_train, y_train)

    predictions = model.predict(X_validation)
    model_metrics = metrics(y_validation, predictions)

    baseline_value = y_train.median()
    baseline_predictions = np.full(
        len(y_validation), baseline_value, dtype=float
    )
    baseline_metrics = metrics(y_validation, baseline_predictions)

    print("\nValidation metrics")
    print("-" * 60)
    for name, value in model_metrics.items():
        print(f"Gradient Boosting {name}: {value:.6f}")

    print("\nGlobal train-median baseline")
    print("-" * 60)
    for name, value in baseline_metrics.items():
        print(f"Baseline {name}: {value:.6f}")

    print(
        "\nMAE improvement vs baseline:",
        f"{baseline_metrics['MAE'] - model_metrics['MAE']:.6f}",
    )

    output = validation[["Date", "Symbol", TARGET]].copy()
    output["Global_Median_Prediction"] = baseline_value
    output["Gradient_Boosting_Prediction"] = predictions

    output_path = Path(
        "data/processed/gradient_boosting_validation_predictions.csv"
    )
    output.to_csv(output_path, index=False)

    print(f"\nSaved validation predictions: {output_path}")
    print(f"Prediction rows: {len(output):,}")
    print("Note: The test split was not evaluated.")


if __name__ == "__main__":
    main()

