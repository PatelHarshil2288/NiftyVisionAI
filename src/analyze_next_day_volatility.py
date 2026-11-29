import pandas as pd

df = pd.read_csv(
    "data/processed/decade_volatility_indicators.csv"
)

df = df.sort_values(["Symbol", "Date"])

indicators = [
    "Volatility_21D_Annualized",
    "ATR_14_Pct",
    "Overnight_Gap_Pct",
    "Intraday_Range_Pct",
    "Volume_Spike_Ratio",
    "Drawdown",
]

# Today's indicators compared with the next trading day's return
df["Next_Abs_Return"] = (
    df.groupby("Symbol")["Daily_Return"]
    .shift(-1)
    .abs()
)

df["Next_Extreme"] = (
    df.groupby("Symbol")["Extreme_Return_Flag"]
    .shift(-1)
)

results = []

for indicator in indicators:
    data = df[
        [indicator, "Next_Abs_Return", "Next_Extreme"]
    ].dropna()

    correlation = data[indicator].corr(
        data["Next_Abs_Return"],
        method="spearman",
    )

    threshold = data[indicator].quantile(0.90)
    top_10 = data[data[indicator] >= threshold]

    overall_rate = data["Next_Extreme"].mean()
    top_rate = top_10["Next_Extreme"].mean()

    lift = (
        top_rate / overall_rate
        if overall_rate > 0
        else float("nan")
    )

    results.append(
        {
            "Indicator": indicator,
            "Spearman_next_abs_return": correlation,
            "Valid_rows": len(data),
            "Top10_next_extreme_rate": top_rate,
            "Overall_next_extreme_rate": overall_rate,
            "Top10_lift": lift,
        }
    )

result_df = pd.DataFrame(results)

print("\nTODAY'S INDICATOR -> NEXT-DAY EXTREME RETURN\n")
print(
    result_df.sort_values(
        "Spearman_next_abs_return",
        ascending=False,
    ).round(4).to_string(index=False)
)