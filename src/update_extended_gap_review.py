import pandas as pd
from pathlib import Path

features_path = Path("data/processed/nifty50_features.csv")
review_path = Path("data/processed/event_review.csv")

dates = ["2001-07-11", "2001-07-26", "2001-08-07", "2001-09-12"]
symbol = "BAJAUTOFIN"

features = pd.read_csv(features_path)
review = pd.read_csv(review_path)

features["Date"] = pd.to_datetime(features["Date"])
review["Date"] = pd.to_datetime(review["Date"])

features = features.sort_values(["Symbol", "Date"])
features["Previous_Record_Close"] = (
    features.groupby("Symbol")["Close"].shift(1)
)

targets = features[
    (features["Symbol"] == symbol)
    & (features["Date"].dt.strftime("%Y-%m-%d").isin(dates))
].copy()

if len(targets) != 4:
    raise ValueError(f"Expected 4 source rows, found {len(targets)}")

existing = review[
    (review["Symbol"] == symbol)
    & (review["Date"].dt.strftime("%Y-%m-%d").isin(dates))
]
if len(existing):
    raise ValueError("Some target rows already exist. No changes made.")

new_rows = []

for _, source in targets.iterrows():
    row = {column: pd.NA for column in review.columns}

    for column in [
        "Date", "Symbol", "Previous_Record_Close", "Prev Close",
        "Open", "High", "Low", "Close", "Daily_Return"
    ]:
        if column in review.columns and column in source.index:
            row[column] = source[column]

    prev_close = source["Prev Close"]
    if pd.notna(prev_close) and prev_close != 0:
        row["Close_to_PrevClose_Ratio"] = source["Close"] / prev_close
        row["Open_to_PrevClose_Ratio"] = source["Open"] / prev_close

    row["Possible_Adjustment_Class"] = "Extended history gap"
    row["Verification_Status"] = "Unverified"
    row["Review_Notes"] = (
        "Source Prev Close matches the previous available recorded close; "
        "calendar gap is 8–15 days. Treat return as a multi-day history-gap "
        "return, not a regular one-session return. No price adjustment inferred."
    )

    new_rows.append(row)

updated = pd.concat([review, pd.DataFrame(new_rows)], ignore_index=True)
updated = updated.sort_values(["Date", "Symbol"])

if updated.duplicated(["Date", "Symbol"]).any():
    raise ValueError("Duplicate Date-Symbol detected. No changes saved.")

updated.to_csv(review_path, index=False)

print("Added rows:", len(new_rows))
print("Review table rows:", len(updated))
print(updated[
    (updated["Symbol"] == symbol)
    & (updated["Date"].dt.strftime("%Y-%m-%d").isin(dates))
][[
    "Date", "Symbol", "Daily_Return", "Possible_Adjustment_Class",
    "Verification_Status", "Review_Notes"
]].to_string(index=False))
