"""Forecast next-21-session realized volatility from information at date t.

This is a research analysis of the dataset's latest decade (2011-01-01 through
2021-04-30). It uses date-based train/validation/test periods and excludes any
row whose forward target crosses its split boundary. Test metrics are reported
only after selecting a model on validation data.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data" / "processed" / "nifty50_features_v2.csv"
OUTPUT = ROOT / "data" / "processed"
START_DATE = pd.Timestamp("2011-01-01")
END_DATE = pd.Timestamp("2021-04-30")
TRAIN_END = pd.Timestamp("2017-12-31")
VALIDATION_END = pd.Timestamp("2019-12-31")
HORIZON = 21
ANNUALIZATION = np.sqrt(252)

FEATURES = [
    "Volatility_21D_Annualized",
    "ATR_14_Pct",
    "Overnight_Gap_Abs",
    "Intraday_Range_Pct",
    "Abs_Daily_Return",
    "Volume_Spike_Log_Ratio",
    "Drawdown_63D",
]


def make_model(kind):
    if kind == "Ridge":
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=10.0)),
        ])
    if kind == "HistGradientBoosting":
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", HistGradientBoostingRegressor(
                max_iter=150,
                learning_rate=0.08,
                max_leaf_nodes=15,
                l2_regularization=1.0,
                random_state=42,
            )),
        ])
    raise ValueError(f"Unknown model: {kind}")


def score_predictions(y_true, predictions, split, model_name):
    pred = np.maximum(np.asarray(predictions, dtype=float), 0.0)
    observed = np.asarray(y_true, dtype=float)
    return {
        "Split": split,
        "Model": model_name,
        "Observations": int(len(observed)),
        "MAE_Annualized_Volatility": float(mean_absolute_error(observed, pred)),
        "RMSE_Annualized_Volatility": float(np.sqrt(mean_squared_error(observed, pred))),
        "R2": float(r2_score(observed, pred)),
        "Spearman_Correlation": float(
            pd.Series(observed).corr(pd.Series(pred), method="spearman")
        ),
    }


def main():
    if not INPUT.exists():
        raise FileNotFoundError(f"Missing feature input: {INPUT}")

    df = pd.read_csv(INPUT, parse_dates=["Date"])
    required = {"Date", "Symbol", "Open", "High", "Low", "Close", "Prev Close", "Volume", "Daily_Return"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Input is missing required columns: {sorted(missing)}")
    if df.duplicated(["Date", "Symbol"]).any():
        raise ValueError("Duplicate Date-Symbol keys found.")

    df = df.loc[df["Date"].between(START_DATE, END_DATE)].copy()
    df = df.sort_values(["Symbol", "Date"]).reset_index(drop=True)
    for col in ["Open", "High", "Low", "Close", "Prev Close", "Volume", "Daily_Return"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    groups = df.groupby("Symbol", sort=False, group_keys=False)
    previous_close = df["Prev Close"].where(df["Prev Close"] > 0)
    true_range = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - previous_close).abs(),
        (df["Low"] - previous_close).abs(),
    ], axis=1).max(axis=1)

    df["ATR_14_Pct"] = true_range.groupby(df["Symbol"]).transform(
        lambda values: values.rolling(14, min_periods=14).mean()
    ) / df["Close"]
    df["Overnight_Gap_Abs"] = (df["Open"] / previous_close - 1).abs()
    df["Intraday_Range_Pct"] = (df["High"] - df["Low"]) / previous_close
    df["Abs_Daily_Return"] = df["Daily_Return"].abs()

    volume_average = groups["Volume"].transform(
        lambda values: values.rolling(21, min_periods=21).mean()
    )
    volume_ratio = df["Volume"] / volume_average.where(volume_average > 0)
    df["Volume_Spike_Log_Ratio"] = np.log(volume_ratio.clip(lower=1e-8))

    trailing_peak = groups["Close"].transform(
        lambda values: values.rolling(63, min_periods=21).max()
    )
    df["Drawdown_63D"] = df["Close"] / trailing_peak - 1

    # Align a 21-session realized-volatility target strictly after feature date t.
    future_returns = np.column_stack([
        groups["Daily_Return"].shift(-offset).to_numpy()
        for offset in range(1, HORIZON + 1)
    ])
    df["Target_Date"] = groups["Date"].shift(-HORIZON)
    complete_targets = np.isfinite(future_returns).all(axis=1)
    target_daily_vol = np.full(len(df), np.nan, dtype=float)
    target_daily_vol[complete_targets] = np.std(
        future_returns[complete_targets], axis=1, ddof=1
    )
    df["Future_Realized_Volatility_21D_Annualized"] = target_daily_vol * ANNUALIZATION

    # Assign the split by feature date and require its entire forward label to stay inside it.
    df["Split"] = np.select(
        [
            (df["Date"] <= TRAIN_END) & (df["Target_Date"] <= TRAIN_END),
            (df["Date"] > TRAIN_END) & (df["Date"] <= VALIDATION_END)
            & (df["Target_Date"] <= VALIDATION_END),
            (df["Date"] > VALIDATION_END) & (df["Date"] <= END_DATE)
            & (df["Target_Date"] <= END_DATE),
        ],
        ["Train", "Validation", "Test"],
        default="Excluded",
    )

    data = df.loc[
        df["Split"].isin(["Train", "Validation", "Test"])
        & df[FEATURES].notna().all(axis=1)
        & df["Future_Realized_Volatility_21D_Annualized"].notna()
    ].copy()

    splits = {name: data.loc[data["Split"].eq(name)].copy() for name in ["Train", "Validation", "Test"]}
    if any(part.empty for part in splits.values()):
        raise ValueError("At least one chronological split is empty.")

    X_train = splits["Train"][FEATURES]
    y_train = splits["Train"]["Future_Realized_Volatility_21D_Annualized"]
    X_valid = splits["Validation"][FEATURES]
    y_valid = splits["Validation"]["Future_Realized_Volatility_21D_Annualized"]

    validation_rows = [score_predictions(
        y_valid,
        splits["Validation"]["Volatility_21D_Annualized"],
        "Validation",
        "Persistence_21D_Volatility",
    )]
    candidates = {}
    for name in ["Ridge", "HistGradientBoosting"]:
        model = make_model(name)
        model.fit(X_train, y_train)
        candidates[name] = model
        validation_rows.append(score_predictions(
            y_valid, model.predict(X_valid), "Validation", name
        ))

    validation_metrics = pd.DataFrame(validation_rows).sort_values(
        "MAE_Annualized_Volatility"
    )
    best_name = validation_metrics.loc[
        validation_metrics["Model"].ne("Persistence_21D_Volatility"), "Model"
    ].iloc[0]

    # Refit the validation-selected model on train + validation, then evaluate once on test.
    fit_data = pd.concat([splits["Train"], splits["Validation"]], ignore_index=True)
    final_model = make_model(best_name)
    final_model.fit(fit_data[FEATURES], fit_data["Future_Realized_Volatility_21D_Annualized"])
    test = splits["Test"].copy()
    test_prediction = np.maximum(final_model.predict(test[FEATURES]), 0.0)
    baseline_prediction = test["Volatility_21D_Annualized"].to_numpy()

    test_metrics = pd.DataFrame([
        score_predictions(
            test["Future_Realized_Volatility_21D_Annualized"],
            baseline_prediction,
            "Test",
            "Persistence_21D_Volatility",
        ),
        score_predictions(
            test["Future_Realized_Volatility_21D_Annualized"],
            test_prediction,
            "Test",
            best_name,
        ),
    ])

    threshold = splits["Train"]["Future_Realized_Volatility_21D_Annualized"].quantile(0.90)
    test["High_Future_Volatility_Event"] = (
        test["Future_Realized_Volatility_21D_Annualized"] >= threshold
    ).astype(int)
    event_rate = test["High_Future_Volatility_Event"].mean()
    association_rows = []
    for feature in FEATURES:
        feature_values = test[feature]
        correlation = feature_values.corr(
            test["Future_Realized_Volatility_21D_Annualized"], method="spearman"
        )
        top_cutoff = feature_values.quantile(0.90)
        selected = feature_values >= top_cutoff
        top_event_rate = test.loc[selected, "High_Future_Volatility_Event"].mean()
        association_rows.append({
            "Indicator": feature,
            "Test_Spearman_with_Future_Volatility": correlation,
            "Test_Top_Decile_Future_High_Volatility_Rate": top_event_rate,
            "Test_Overall_High_Volatility_Rate": event_rate,
            "Test_Top_Decile_Lift": top_event_rate / event_rate if event_rate else np.nan,
        })

    # Permutation importance uses a fixed random sample of the held-out test set.
    sample = test.sample(n=min(12000, len(test)), random_state=42)
    importance = permutation_importance(
        final_model,
        sample[FEATURES],
        sample["Future_Realized_Volatility_21D_Annualized"],
        scoring="neg_mean_absolute_error",
        n_repeats=5,
        random_state=42,
        n_jobs=-1,
    )
    importance_df = pd.DataFrame({
        "Indicator": FEATURES,
        "MAE_Increase_When_Permuted": importance.importances_mean,
        "Permutation_Std": importance.importances_std,
    }).sort_values("MAE_Increase_When_Permuted", ascending=False)

    predictions = test[["Date", "Target_Date", "Symbol"]].copy()
    predictions["Observed_Future_Realized_Volatility_21D_Annualized"] = test[
        "Future_Realized_Volatility_21D_Annualized"
    ].to_numpy()
    predictions["Persistence_21D_Volatility"] = baseline_prediction
    predictions[f"{best_name}_Forecast"] = test_prediction

    event_rows = []
    for split_name, part in splits.items():
        event_rows.append({
            "Split": split_name,
            "Rows": len(part),
            "Train_90th_Percentile_Threshold": threshold,
            "High_Volatility_Rate_At_Train_Threshold": float(
                (part["Future_Realized_Volatility_21D_Annualized"] >= threshold).mean()
            ),
        })

    OUTPUT.mkdir(parents=True, exist_ok=True)
    validation_metrics.to_csv(OUTPUT / "volatility_forecast_validation_metrics.csv", index=False)
    test_metrics.to_csv(OUTPUT / "volatility_forecast_test_metrics.csv", index=False)
    pd.DataFrame(event_rows).to_csv(OUTPUT / "volatility_forecast_split_event_rates.csv", index=False)
    importance_df.to_csv(OUTPUT / "volatility_indicator_permutation_importance.csv", index=False)
    pd.DataFrame(association_rows).sort_values(
        "Test_Spearman_with_Future_Volatility", ascending=False
    ).to_csv(OUTPUT / "volatility_indicator_test_associations.csv", index=False)
    predictions.to_csv(OUTPUT / "volatility_forecast_test_predictions.csv", index=False)

    print("Volatility forecast analysis saved.")
    print("Period:", START_DATE.date(), "to", END_DATE.date())
    print("Target: next 21 observed-session realized volatility, annualized")
    print("Split rows:", {name: len(part) for name, part in splits.items()})
    print("Selected on validation MAE:", best_name)
    print("Train q90 future-volatility event threshold:", round(float(threshold), 6))
    print("Event rates at fixed train threshold:\n", pd.DataFrame(event_rows).to_string(index=False))
    print("Validation results:\n", validation_metrics.to_string(index=False))
    print("Held-out test results:\n", test_metrics.to_string(index=False))
    print("Test indicator associations:\n", pd.DataFrame(association_rows).sort_values(
        "Test_Spearman_with_Future_Volatility", ascending=False
    ).to_string(index=False))
    print("Held-out permutation importance:\n", importance_df.to_string(index=False))


if __name__ == "__main__":
    main()
