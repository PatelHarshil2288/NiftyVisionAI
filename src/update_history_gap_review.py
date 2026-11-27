from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
FEATURES_FILE = ROOT / "data" / "processed" / "nifty50_features.csv"
REVIEW_FILE = ROOT / "data" / "processed" / "event_review.csv"

TARGET_DATE = "2001-07-02"
TARGET_SYMBOLS = ["GAIL", "INDUSINDBK", "KOTAKMAH", "SHREECEM"]

features = pd.read_csv(FEATURES_FILE, parse_dates=["Date"])
features = features.sort_values(["Symbol", "Date"]).reset_index(drop=True)

features["Previous_Record_Close"] = (
    features.groupby("Symbol")["Close"].shift(1)
)

source_rows = features[
    (features["Date"] == pd.Timestamp(TARGET_DATE))
    & features["Symbol"].isin(TARGET_SYMBOLS)
].copy()

if set(source_rows["Symbol"]) != set(TARGET_SYMBOLS):
    raise ValueError("Not all four target source rows were found.")

review = pd.read_csv(REVIEW_FILE)
review["Date"] = pd.to_datetime(review["Date"]).dt.strftime("%Y-%m-%d")

for _, source in source_rows.iterrows():
    date = source["Date"].strftime("%Y-%m-%d")
    symbol = source["Symbol"]

    mask = (review["Date"] == date) & (review["Symbol"] == symbol)

    gap_note = (
        "History coverage gap: no prior stored record for this symbol "
        "for 468 days. Daily_Return uses source Prev Close; the previous "
        "recorded close is stale. Return is source-consistent but represents "
        "a major history gap, not a verified one-session return. "
        "No corporate action conclusion; remains Unverified."
    )

    if mask.any():
        review.loc[mask, "Possible_Adjustment_Class"] = (
            "History coverage gap"
        )
        review.loc[mask, "Review_Notes"] = gap_note
        # Preserve existing Verification_Status and anomaly flags.
        continue

    prev_close = float(source["Prev Close"])
    open_price = float(source["Open"])
    high = float(source["High"])
    low = float(source["Low"])
    close = float(source["Close"])
    daily_return = float(source["Daily_Return"])
    previous_record_close = float(source["Previous_Record_Close"])

    new_row = {column: np.nan for column in review.columns}

    new_row.update(
        {
            "Date": date,
            "Symbol": symbol,
            "Previous_Record_Close": previous_record_close,
            "Prev Close": prev_close,
            "Open": open_price,
            "High": high,
            "Low": low,
            "Close": close,
            "Daily_Return": daily_return,
            "Close_to_PrevClose_Ratio": close / prev_close,
            "Open_to_PrevClose_Ratio": open_price / prev_close,
            "Extreme_Return_Flag": abs(daily_return) >= 0.20,
            "Large_Overnight_Gap_Flag": (
                abs(open_price / prev_close - 1) >= 0.20
            ),
            "OHLC_Consistency_Flag": not (
                low <= min(open_price, close)
                and max(open_price, close) <= high
            ),
            "Possible_Adjustment_Class": "History coverage gap",
            "Verification_Status": "Unverified",
            "Review_Notes": gap_note,
        }
    )

    review = pd.concat(
        [review, pd.DataFrame([new_row])],
        ignore_index=True,
    )

review["Date"] = pd.to_datetime(review["Date"]).dt.strftime("%Y-%m-%d")
review = review.sort_values(["Date", "Symbol"]).reset_index(drop=True)

review.to_csv(REVIEW_FILE, index=False)

print("History-gap review update complete.")
print("Target rows:")
print(
    review[
        (review["Date"] == TARGET_DATE)
        & review["Symbol"].isin(TARGET_SYMBOLS)
    ][
        [
            "Date",
            "Symbol",
            "Possible_Adjustment_Class",
            "Verification_Status",
            "Review_Notes",
        ]
    ].to_string(index=False)
)
print("Updated file:", REVIEW_FILE)
