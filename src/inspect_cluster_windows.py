from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

FEATURES_FILE = ROOT / "data" / "processed" / "nifty50_features.csv"
REVIEW_FILE = ROOT / "data" / "processed" / "event_review.csv"

features = pd.read_csv(FEATURES_FILE)
review = pd.read_csv(REVIEW_FILE)

features["Date"] = pd.to_datetime(features["Date"])
review["Date"] = pd.to_datetime(review["Date"])

# Use every trading date in the full feature dataset.
trading_dates = (
    features["Date"]
    .dropna()
    .drop_duplicates()
    .sort_values()
    .reset_index(drop=True)
)

target_dates = [
    "2001-07-02",
    "2004-05-18",
    "2008-10-31",
    "2009-05-18",
    "2020-03-23",
]

for target_text in target_dates:
    target = pd.Timestamp(target_text)

    matches = trading_dates[trading_dates == target].index

    if len(matches) == 0:
        print(f"\nTarget date not found in features: {target.date()}")
        continue

    i = matches[0]

    # Actual consecutive trading dates: two before, target, two after.
    window_dates = trading_dates.iloc[
        max(0, i - 2): min(len(trading_dates), i + 3)
    ].tolist()

    window = features[features["Date"].isin(window_dates)].copy()

    window["Abs_Return"] = window["Daily_Return"].abs()
    window["Overnight_Gap"] = (
        window["Open"] / window["Prev Close"] - 1
    )
    window["Abs_Overnight_Gap"] = window["Overnight_Gap"].abs()

    print("\n" + "=" * 90)
    print("TARGET DATE:", target.date())
    print("Consecutive trading dates:")
    print([d.date() for d in window_dates])

    summary = (
        window.groupby("Date")
        .agg(
            stocks=("Symbol", "nunique"),
            returns_over_20pct=(
                "Abs_Return", lambda x: (x >= 0.20).sum()
            ),
            gaps_over_20pct=(
                "Abs_Overnight_Gap", lambda x: (x >= 0.20).sum()
            ),
            largest_up=("Daily_Return", "max"),
            largest_down=("Daily_Return", "min"),
        )
        .sort_index()
    )

    print("\nAll-stock daily summary:")
    print(summary.to_string())

    # Show every stock with a large return or overnight gap.
    notable = window[
        (window["Abs_Return"] >= 0.20)
        | (window["Abs_Overnight_Gap"] >= 0.20)
    ].copy()

    print("\nNotable full-dataset rows:")
    if notable.empty:
        print("No returns or overnight gaps >= 20% in this window.")
    else:
        print(
            notable[
                [
                    "Date", "Symbol", "Prev Close", "Open",
                    "Close", "Daily_Return", "Overnight_Gap"
                ]
            ]
            .sort_values(["Date", "Symbol"])
            .to_string(index=False)
        )

    # Show which of these rows were part of the manual review.
    unverified = review[
        review["Verification_Status"]
        .str.contains("unverified", case=False, na=False)
    ]

    reviewed_window = unverified[
        unverified["Date"].isin(window_dates)
    ]

    print("\nUnverified review rows in this window:")
    if reviewed_window.empty:
        print("None")
    else:
        print(
            reviewed_window[
                [
                    "Date", "Symbol", "Daily_Return",
                    "Close_to_PrevClose_Ratio",
                    "Extreme_Return_Flag",
                    "Large_Overnight_Gap_Flag"
                ]
            ]
            .sort_values(["Date", "Symbol"])
            .to_string(index=False)
        )