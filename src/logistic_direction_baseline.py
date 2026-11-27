from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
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
    data = df.copy()

    data["Close_to_Open"] = data["Close"] / data["Open"] - 1
    data["High_to_Close"] = data["High"] / data["Close"] - 1
    data["Close_to_Low"] = data["Close"] / data["Low"] - 1
    data["VWAP_to_Close"] = data["VWAP"] / data["Close"] - 1

    data["Log_Volume"] = np.log1p(data["Volume"])
    data["Log_Turnover"] = np.log1p(data["Turnover"])

    data["Target_Up"] = (data[TARGET] > 0).astype(int)

    return data


def print_metrics(name, y_true, predictions, probabilities):
    print(f"\n{name}")
    print("-" * 60)
    print(f"Accuracy:          {accuracy_score(y_true, predictions):.6f}")
    print(
        f"Balanced Accuracy: "
        f"{balanced_accuracy_score(y_true, predictions):.6f}"
    )
    print(f"Precision:         {precision_score(y_true, predictions, zero_division=0):.6f}")
    print(f"Recall:            {recall_score(y_true, predictions, zero_division=0):.6f}")
    print(f"ROC-AUC:           {roc_auc_score(y_true, probabilities):.6f}")


def main():
    df = pd.read_csv(DATA_PATH)
    df = make_features(df)

    train = df[df["Split"] == "Train"].copy()
    validation = df[df["Split"] == "Validation"].copy()

    X_train = train[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y_train = train["Target_Up"]

    X_validation = validation[
        NUMERIC_FEATURES + CATEGORICAL_FEATURES
    ]
    y_validation = validation["Target_Up"]

    print(f"Training rows:   {len(train):,}")
    print(f"Validation rows: {len(validation):,}")
    print(f"Train positive rate: {y_train.mean():.6f}")
    print(f"Validation positive rate: {y_validation.mean():.6f}")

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

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                LogisticRegression(
                    C=1.0,
                    max_iter=1000,
                    class_weight=None,
                    random_state=42,
                ),
            ),
        ]
    )

    print("\nTraining Logistic Regression...")
    model.fit(X_train, y_train)

    predictions = model.predict(X_validation)
    probabilities = model.predict_proba(X_validation)[:, 1]

    print_metrics(
        "Logistic Regression validation",
        y_validation,
        predictions,
        probabilities,
    )

    majority_class = int(y_train.mean() >= 0.5)
    baseline_predictions = np.full(
        len(y_validation), majority_class, dtype=int
    )
    baseline_probabilities = np.full(
        len(y_validation), y_train.mean(), dtype=float
    )

    print_metrics(
        "Majority-class baseline",
        y_validation,
        baseline_predictions,
        baseline_probabilities,
    )

    output = validation[["Date", "Symbol", TARGET]].copy()
    output["Actual_Up"] = y_validation.to_numpy()
    output["Predicted_Up"] = predictions
    output["Probability_Up"] = probabilities

    output_path = Path(
        "data/processed/logistic_direction_validation_predictions.csv"
    )
    output.to_csv(output_path, index=False)

    print(f"\nSaved validation predictions: {output_path}")
    print(f"Prediction rows: {len(output):,}")
    print("Note: The test split was not evaluated.")


if __name__ == "__main__":
    main()
