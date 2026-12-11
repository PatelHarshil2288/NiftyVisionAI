from pathlib import Path
import pandas as pd
import math
import sys

ROOT = Path(__file__).resolve().parents[1]

EVENT_CANDIDATES = [
    ROOT / "data" / "processed" / "corporate_action_events.csv",
]
MAPPING_CANDIDATES = [
    ROOT / "historical_ticker_mapping_audit.csv",
    ROOT / "audit" / "historical_ticker_mapping_audit.csv",
    ROOT / "data" / "processed" / "historical_ticker_mapping_audit.csv",
]
OUTPUT_DIR = ROOT / "data" / "processed"
DETAIL_OUTPUT = OUTPUT_DIR / "corporate_action_cumulative_factor_audit.csv"
SUMMARY_OUTPUT = OUTPUT_DIR / "corporate_action_cumulative_factor_company_summary.csv"
REPORT_OUTPUT = OUTPUT_DIR / "corporate_action_cumulative_factor_audit_report.txt"


def find_file(candidates, label):
    for path in candidates:
        if path.exists():
            return path
    searched = "\n".join(f"  - {p}" for p in candidates)
    raise FileNotFoundError(f"{label} not found. Checked:\n{searched}")


def read_csv(path):
    last_error = None
    for encoding in ("utf-8-sig", "utf-8", "cp1252"):
        try:
            return pd.read_csv(path, encoding=encoding, low_memory=False)
        except UnicodeDecodeError as exc:
            last_error = exc
    raise last_error


def clean_symbol(value):
    if pd.isna(value):
        return ""
    return str(value).strip().upper()


def main():
    print("=" * 76)
    print("READ-ONLY CORPORATE-ACTION CUMULATIVE FACTOR AUDIT")
    print("=" * 76)
    print("Project:", ROOT)

    event_path = find_file(EVENT_CANDIDATES, "Corporate-action event register")
    mapping_path = find_file(MAPPING_CANDIDATES, "Historical ticker mapping audit")
    events = read_csv(event_path)
    mapping = read_csv(mapping_path)

    required_events = {"Date", "Symbol", "Factor", "Action", "Verification"}
    required_mapping = {"Old_Symbol", "Next_Symbol"}
    if not required_events.issubset(events.columns):
        raise ValueError(f"Event register missing columns: {required_events - set(events.columns)}")
    if not required_mapping.issubset(mapping.columns):
        raise ValueError(f"Ticker mapping file missing columns: {required_mapping - set(mapping.columns)}")

    events["Date"] = pd.to_datetime(events["Date"], errors="coerce")
    events["Symbol"] = events["Symbol"].map(clean_symbol)
    events["Factor"] = pd.to_numeric(events["Factor"], errors="coerce")
    events["Action"] = events["Action"].fillna("").astype(str).str.strip()
    events["Verification"] = events["Verification"].fillna("").astype(str).str.strip()

    if events["Date"].isna().any():
        bad = events.loc[events["Date"].isna()]
        raise ValueError(f"Invalid event dates found:\n{bad.to_string(index=False)}")
    if (events["Symbol"] == "").any():
        raise ValueError("Blank event symbols found.")
    if events.duplicated(["Date", "Symbol"]).any():
        dup = events.loc[events.duplicated(["Date", "Symbol"], keep=False)]
        raise ValueError(f"Duplicate Date+Symbol events found:\n{dup.to_string(index=False)}")

    # Build a directed old-ticker -> new-ticker map from the existing mapping audit.
    alias_map = {}
    mapping_conflicts = []
    for _, row in mapping.iterrows():
        old = clean_symbol(row["Old_Symbol"])
        new = clean_symbol(row["Next_Symbol"])
        if not old or not new or old == new:
            continue
        if old in alias_map and alias_map[old] != new:
            mapping_conflicts.append((old, alias_map[old], new))
        else:
            alias_map[old] = new

    if mapping_conflicts:
        raise ValueError(f"Conflicting old-symbol mappings found: {mapping_conflicts}")

    def canonical_symbol(symbol):
        current = symbol
        visited = []
        while current in alias_map:
            if current in visited:
                raise ValueError(f"Ticker alias cycle detected: {' -> '.join(visited + [current])}")
            visited.append(current)
            current = alias_map[current]
        return current

    events["Canonical_Company"] = events["Symbol"].map(canonical_symbol)

    # Every action must be classified from the supplied Action description.
    action_lower = events["Action"].str.lower()
    demerger_mask = action_lower.str.contains(r"demerger|special price discovery|price adjustment", regex=True)
    combined_mask = action_lower.str.contains("split", regex=False) & action_lower.str.contains("bonus", regex=False)
    split_mask = action_lower.str.contains("split", regex=False) & ~combined_mask
    bonus_mask = action_lower.str.contains("bonus", regex=False) & ~combined_mask

    events["Event_Type_Audit"] = "UNCLASSIFIED — manual review"
    events.loc[bonus_mask, "Event_Type_Audit"] = "Bonus / share-count action"
    events.loc[split_mask, "Event_Type_Audit"] = "Split / share-count action"
    events.loc[combined_mask, "Event_Type_Audit"] = "Combined split + bonus"
    events.loc[demerger_mask, "Event_Type_Audit"] = "Demerger / special price discovery"

    unclassified_mask = events["Event_Type_Audit"].str.startswith("UNCLASSIFIED")
    events["Include_In_Share_Count_Factor"] = ~(demerger_mask | unclassified_mask)
    events["Audit_Flag"] = ""
    events.loc[events["Factor"].isna(), "Audit_Flag"] += "MISSING_FACTOR;"
    events.loc[events["Factor"].notna() & (events["Factor"] <= 1), "Audit_Flag"] += "FACTOR_NOT_GREATER_THAN_1;"
    events.loc[events["Event_Type_Audit"].str.startswith("UNCLASSIFIED"), "Audit_Flag"] += "UNCLASSIFIED_ACTION;"
    events.loc[demerger_mask, "Audit_Flag"] += "EXCLUDED_FROM_SHARE_COUNT_FACTOR;"
    events.loc[events["Symbol"] != events["Canonical_Company"], "Audit_Flag"] += "ALIAS_CONSOLIDATION_REQUIRED;"

    # Alias group membership for transparent review.
    all_symbols = set(events["Symbol"]) | set(alias_map) | set(alias_map.values())
    groups = {}
    for symbol in all_symbols:
        canonical = canonical_symbol(symbol)
        groups.setdefault(canonical, set()).add(symbol)
    events["Alias_Group"] = events["Canonical_Company"].map(
        lambda c: ";".join(sorted(groups.get(c, {c})))
    )

    # Cumulative factors are calculated on canonical company identity, chronologically.
    events = events.sort_values(["Canonical_Company", "Date", "Symbol"]).reset_index(drop=True)
    detail_rows = []

    for canonical, group in events.groupby("Canonical_Company", sort=True):
        group = group.sort_values(["Date", "Symbol"]).reset_index(drop=True)
        applicable = []
        for _, row in group.iterrows():
            include = bool(row["Include_In_Share_Count_Factor"])
            factor = float(row["Factor"]) if pd.notna(row["Factor"]) else float("nan")
            if include and math.isfinite(factor) and factor > 1:
                applicable.append(factor)
            else:
                applicable.append(1.0)

        total_factor = math.prod(applicable)
        prefix = 1.0
        for i, (_, row) in enumerate(group.iterrows()):
            factor = float(row["Factor"]) if pd.notna(row["Factor"]) else float("nan")
            include = bool(row["Include_In_Share_Count_Factor"])
            valid_share_factor = include and math.isfinite(factor) and factor > 1

            # Product of this event and all later share-count events:
            # this is the multiplier for volume observations strictly before this event.
            suffix_including_current = math.prod(applicable[i:])
            # Product of later events only: multiplier for event-date volume and dates after
            # this event, until another event occurs.
            suffix_after_current = math.prod(applicable[i + 1:])

            record = row.to_dict()
            record["Event_Sequence_For_Company"] = i + 1
            record["Cumulative_Share_Count_Factor_Before_Event"] = prefix
            record["Cumulative_Share_Count_Factor_After_Event"] = (
                prefix * factor if valid_share_factor else prefix
            )
            record["Volume_Multiplier_For_Rows_Strictly_Before_Event_Date"] = (
                suffix_including_current if valid_share_factor else suffix_after_current
            )
            record["Volume_Multiplier_For_Event_Date_Before_Later_Actions"] = suffix_after_current
            record["Total_Cumulative_Share_Count_Factor_To_End"] = total_factor
            record["Volume_Adjustment_Approved"] = "NO — audit only; independent approval required"
            if not valid_share_factor and include:
                record["Audit_Flag"] = str(record["Audit_Flag"]) + "INVALID_SHARE_FACTOR;"
            detail_rows.append(record)

            if valid_share_factor:
                prefix *= factor

    detail = pd.DataFrame(detail_rows)
    detail["Date"] = pd.to_datetime(detail["Date"]).dt.strftime("%Y-%m-%d")
    detail = detail.sort_values(["Canonical_Company", "Date", "Symbol"])

    # Company-level roll-up: useful for seeing repeated actions and alias consolidation.
    summary_rows = []
    for canonical, group in detail.groupby("Canonical_Company", sort=True):
        share_events = group[group["Include_In_Share_Count_Factor"] == True]
        factors = pd.to_numeric(share_events["Factor"], errors="coerce")
        valid_factors = factors[factors > 1]
        summary_rows.append({
            "Canonical_Company": canonical,
            "Alias_Group": group["Alias_Group"].iloc[0],
            "Event_Count_Total": len(group),
            "Share_Count_Event_Count": len(share_events),
            "Excluded_Demerger_or_Special_Event_Count": int((group["Include_In_Share_Count_Factor"] == False).sum()),
            "Share_Count_Factors_In_Date_Order": " × ".join(f"{x:g}" for x in valid_factors),
            "Total_Cumulative_Share_Count_Factor_To_End": math.prod(valid_factors.tolist()) if len(valid_factors) else 1.0,
            "Event_Dates": ";".join(group["Date"].astype(str)),
            "Event_Symbols": ";".join(group["Symbol"].astype(str)),
            "Needs_Alias_Engine_Handling": "YES" if any(group["Symbol"] != canonical) else "NO",
            "Approval_Status": "NOT APPROVED — audit only",
        })
    summary = pd.DataFrame(summary_rows).sort_values("Canonical_Company")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    detail.to_csv(DETAIL_OUTPUT, index=False, encoding="utf-8-sig")
    summary.to_csv(SUMMARY_OUTPUT, index=False, encoding="utf-8-sig")

    # Text report with high-level checks and all alias-consolidated timelines.
    lines = [
        "CORPORATE-ACTION CUMULATIVE FACTOR AUDIT",
        "=" * 72,
        f"Event register: {event_path}",
        f"Ticker mapping audit: {mapping_path}",
        f"Total event rows: {len(events)}",
        f"Canonical companies: {events['Canonical_Company'].nunique()}",
        f"Alias-mapped event rows: {int((events['Symbol'] != events['Canonical_Company']).sum())}",
        f"Share-count events: {int(events['Include_In_Share_Count_Factor'].sum())}",
        f"Excluded demerger/special events: {int((~events['Include_In_Share_Count_Factor']).sum())}",
        f"Unclassified actions: {int(events['Event_Type_Audit'].str.startswith('UNCLASSIFIED').sum())}",
        "",
        "IMPORTANT INTERPRETATION",
        "- For a historical row dated before an event, that event's share-count factor is part of the future volume multiplier.",
        "- For the event-date Volume itself, the current event factor is NOT applied; only later events are included.",
        "- Demerger/special price-discovery factors are excluded from share-count volume multipliers.",
        "- These are mathematical audit outputs, not permission to alter production data.",
        "- This audit does not verify legal ex-dates or action ratios; it relies on the supplied event register and ticker mapping.",
        "",
        "COMPANY TIMELINES",
    ]
    for canonical, group in detail.groupby("Canonical_Company", sort=True):
        lines.append(f"\n{canonical} | aliases: {group['Alias_Group'].iloc[0]}")
        for _, row in group.sort_values("Date").iterrows():
            lines.append(
                f"  {row['Date']} {row['Symbol']} factor={row['Factor']} "
                f"type={row['Event_Type_Audit']} "
                f"pre-event-volume-multiplier={row['Volume_Multiplier_For_Rows_Strictly_Before_Event_Date']} "
                f"event-date-volume-multiplier={row['Volume_Multiplier_For_Event_Date_Before_Later_Actions']} "
                f"flag={row['Audit_Flag']}"
            )

    REPORT_OUTPUT.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\nAUDIT RESULTS")
    print("-" * 72)
    print("Event rows:", len(events))
    print("Canonical companies:", events["Canonical_Company"].nunique())
    print("Alias-mapped event rows:", int((events["Symbol"] != events["Canonical_Company"]).sum()))
    print("Share-count events:", int(events["Include_In_Share_Count_Factor"].sum()))
    print("Excluded demerger/special events:", int((~events["Include_In_Share_Count_Factor"]).sum()))
    print("Unclassified actions:", int(events["Event_Type_Audit"].str.startswith("UNCLASSIFIED").sum()))
    print("\nOutputs:")
    print(DETAIL_OUTPUT)
    print(SUMMARY_OUTPUT)
    print(REPORT_OUTPUT)
    print("\nNo source, event-register, or production adjustment files were modified.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nAUDIT FAILED: {exc}", file=sys.stderr)
        raise
