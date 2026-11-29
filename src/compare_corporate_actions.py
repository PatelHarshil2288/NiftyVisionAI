import pandas as pd

events_path = "data/processed/corporate_action_events.csv"
candidates_path = "data/processed/price_scale_discontinuity_candidates.csv"

events = pd.read_csv(events_path)
candidates = pd.read_csv(candidates_path)

events["Date"] = pd.to_datetime(events["Date"])
candidates["Date"] = pd.to_datetime(candidates["Date"])

matches = events.merge(
    candidates[["Date", "Symbol", "Scale_Ratio"]],
    on=["Date", "Symbol"],
    how="left",
    indicator=True,
)

print("EVENT REGISTER MATCHES:")
print(
    matches[
        ["Date", "Symbol", "Factor", "Action", "Scale_Ratio", "_merge"]
    ].to_string(index=False)
)

missing = candidates.merge(
    events[["Date", "Symbol"]],
    on=["Date", "Symbol"],
    how="left",
    indicator=True,
)

missing = missing[missing["_merge"] == "left_only"]

print("\nSCANNER CANDIDATES NOT IN REGISTER:")
print(
    missing[["Date", "Symbol", "Scale_Ratio"]].to_string(index=False)
)