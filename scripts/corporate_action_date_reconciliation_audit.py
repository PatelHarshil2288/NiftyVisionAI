from __future__ import annotations

import argparse
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd


EX_DATE_PATTERN = re.compile(
    r"(?:(?:official|published)\s+)?ex[- ]date\s*(?:is\s*|:\s*)?(\d{4}-\d{2}-\d{2})",
    flags=re.IGNORECASE,
)


def first_existing(paths: list[Path], label: str) -> Path:
    for path in paths:
        if path.exists():
            return path
    searched = "\n".join(str(path) for path in paths)
    raise FileNotFoundError(f"Could not find {label}. Checked:\n{searched}")


def find_inputs(root: Path) -> tuple[Path, Path, Path]:
    cleaned = first_existing(
        [
            root / "data" / "processed" / "nifty50_cleaned.csv",
            root / "nifty50_cleaned.csv",
        ],
        "nifty50_cleaned.csv",
    )
    events = first_existing(
        [
            root / "data" / "processed" / "corporate_action_events.csv",
            root / "corporate_action_events.csv",
            root / "corporate_action_events(2).csv",
            root / "corporate_action_events(1).csv",
        ],
        "corporate_action_events.csv",
    )
    mapping = first_existing(
        [
            root / "audit" / "historical_ticker_mapping_audit.csv",
            root / "historical_ticker_mapping_audit.csv",
            root / "data" / "processed" / "historical_ticker_mapping_audit.csv",
        ],
        "historical_ticker_mapping_audit.csv",
    )
    return cleaned, events, mapping


def extract_explicit_ex_dates(action: str, verification: str):
    candidates: list[pd.Timestamp] = []
    source_fields: list[str] = []
    for field_name, text_value in [("Action", action), ("Verification", verification)]:
        for match in EX_DATE_PATTERN.finditer(text_value):
            candidates.append(pd.Timestamp(match.group(1)))
            source_fields.append(field_name)
    unique_candidates = sorted(set(candidates))
    conflict = len(unique_candidates) > 1
    ex_date = unique_candidates[0] if len(unique_candidates) == 1 else pd.NaT
    return ex_date, sorted(set(source_fields)), conflict


def ticker_family(event_symbol: str, reverse_map: dict[str, set[str]]) -> list[str]:
    found = {event_symbol}
    stack = [event_symbol]
    while stack:
        current = stack.pop()
        for old_symbol in reverse_map.get(current, set()):
            if old_symbol not in found:
                found.add(old_symbol)
                stack.append(old_symbol)
    return sorted(found)


def main():
    parser = argparse.ArgumentParser(
        description="Audit explicit corporate-action ex-dates against observed price-scale transition dates."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Project root. Defaults to the parent of the scripts directory.",
    )
    args = parser.parse_args()
    root = args.root.resolve()

    cleaned_path, events_path, mapping_path = find_inputs(root)
    df = pd.read_csv(cleaned_path, low_memory=False)
    events = pd.read_csv(events_path, low_memory=False)
    mapping = pd.read_csv(mapping_path, low_memory=False)

    required_cleaned = {"Date", "Symbol", "Prev Close", "Open", "High", "Low", "Close", "Volume", "Turnover"}
    required_events = {"Date", "Symbol", "Factor", "Action", "Verification"}
    required_mapping = {"Old_Symbol", "Next_Symbol"}
    for label, frame, required in [
        ("cleaned dataset", df, required_cleaned),
        ("event register", events, required_events),
        ("ticker mapping audit", mapping, required_mapping),
    ]:
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{label} is missing required columns: {sorted(missing)}")

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    events["Date"] = pd.to_datetime(events["Date"], errors="coerce")
    if df["Date"].isna().any() or events["Date"].isna().any():
        raise ValueError("Invalid dates found in cleaned dataset or event register.")

    df["Symbol"] = df["Symbol"].astype(str).str.strip().str.upper()
    events["Symbol"] = events["Symbol"].astype(str).str.strip().str.upper()

    reverse_map: dict[str, set[str]] = defaultdict(set)
    for _, row in mapping.iterrows():
        old_symbol = str(row["Old_Symbol"]).strip().upper()
        next_symbol = str(row["Next_Symbol"]).strip().upper()
        if old_symbol and next_symbol and old_symbol != next_symbol:
            reverse_map[next_symbol].add(old_symbol)

    audit_rows = []
    detail_rows = []

    for row_number, event in events.iterrows():
        transition_date = event["Date"]
        symbol = event["Symbol"]
        action = "" if pd.isna(event["Action"]) else str(event["Action"])
        verification = "" if pd.isna(event["Verification"]) else str(event["Verification"])

        ex_date, source_fields, conflict = extract_explicit_ex_dates(action, verification)
        if conflict:
            status = "CONFLICTING_EX_DATE_CANDIDATES"
        elif pd.isna(ex_date):
            status = "NO_EX_DATE_EXPLICITLY_DATED_IN_REGISTER"
        elif ex_date < transition_date:
            status = "EX_DATE_BEFORE_PRICE_TRANSITION"
        elif ex_date == transition_date:
            status = "EX_DATE_MATCHES_PRICE_TRANSITION"
        else:
            status = "EX_DATE_AFTER_PRICE_TRANSITION"

        family = ticker_family(symbol, reverse_map)
        family_rows = df[df["Symbol"].isin(family)]
        family_transition_rows = family_rows[family_rows["Date"] == transition_date]
        exact_transition_rows = family_transition_rows[family_transition_rows["Symbol"] == symbol]

        intervening_count = 0
        if not pd.isna(ex_date) and ex_date < transition_date:
            intervening = family_rows[
                (family_rows["Date"] >= ex_date) & (family_rows["Date"] < transition_date)
            ]
            intervening_count = len(intervening)

            window = family_rows[
                (family_rows["Date"] >= ex_date) & (family_rows["Date"] <= transition_date)
            ].sort_values(["Date", "Symbol"])

            for _, observation in window.iterrows():
                obs_date = observation["Date"]
                if obs_date == transition_date:
                    position = "PRICE_SCALE_TRANSITION_DATE"
                elif obs_date == ex_date:
                    position = "OFFICIAL_EX_DATE_CANDIDATE"
                else:
                    position = "BETWEEN_EX_DATE_AND_PRICE_TRANSITION"

                detail_rows.append(
                    {
                        "Register_Event_Date": transition_date.strftime("%Y-%m-%d"),
                        "Symbol_In_Event_Register": symbol,
                        "Observed_Symbol": observation["Symbol"],
                        "Official_Ex_Date_Candidate": ex_date.strftime("%Y-%m-%d"),
                        "Price_Scale_Transition_Date": transition_date.strftime("%Y-%m-%d"),
                        "Observation_Date": obs_date.strftime("%Y-%m-%d"),
                        "Session_Position": position,
                        "Is_Intervening_Session": bool(obs_date < transition_date),
                        "Prev Close": observation.get("Prev Close"),
                        "Open": observation.get("Open"),
                        "High": observation.get("High"),
                        "Low": observation.get("Low"),
                        "Close": observation.get("Close"),
                        "Volume": observation.get("Volume"),
                        "Turnover": observation.get("Turnover"),
                    }
                )

        audit_rows.append(
            {
                "Event_Register_Row": row_number + 1,
                "Symbol": symbol,
                "Factor": event["Factor"],
                "Action": action,
                "Verification": verification,
                "Price_Scale_Transition_Date": transition_date.strftime("%Y-%m-%d"),
                "Explicit_Ex_Date_Candidate": "" if pd.isna(ex_date) else ex_date.strftime("%Y-%m-%d"),
                "Ex_Date_Candidate_Source_Field": ";".join(source_fields),
                "Ex_Date_Date_Conflict": conflict,
                "Date_Reconciliation_Status": status,
                "Ticker_Family_Used_For_Data_Check": ";".join(family),
                "Family_Rows_On_Transition_Date": len(family_transition_rows),
                "Exact_Event_Symbol_Rows_On_Transition_Date": len(exact_transition_rows),
                "Observed_Intervening_Sessions_ExDate_Inclusive_Transition_Exclusive": intervening_count,
            }
        )

    audit = pd.DataFrame(audit_rows)
    details = pd.DataFrame(detail_rows)
    mismatches = audit[audit["Date_Reconciliation_Status"] == "EX_DATE_BEFORE_PRICE_TRANSITION"]
    total_intervening = int(
        mismatches["Observed_Intervening_Sessions_ExDate_Inclusive_Transition_Exclusive"].sum()
    )

    output_dir = root / "data" / "processed" / "corporate_action_date_reconciliation"
    output_dir.mkdir(parents=True, exist_ok=True)

    audit_file = output_dir / "corporate_action_event_date_reconciliation.csv"
    detail_file = output_dir / "corporate_action_intervening_session_detail.csv"
    report_file = output_dir / "corporate_action_date_reconciliation_report.txt"

    audit.to_csv(audit_file, index=False)
    details.to_csv(detail_file, index=False)

    report_lines = [
        "CORPORATE-ACTION DATE RECONCILIATION AUDIT",
        "=" * 76,
        f"Cleaned dataset rows: {len(df):,}",
        f"Cleaned dataset symbols: {df['Symbol'].nunique():,}",
        f"Event register rows: {len(events):,}",
        f"Ticker mapping rows: {len(mapping):,}",
        f"Events with explicit ex-date candidates in Action/Verification text: {int(audit['Explicit_Ex_Date_Candidate'].ne('').sum()):,}",
        f"Events with ex-date candidate earlier than price-scale transition: {len(mismatches):,}",
        f"Observed intervening trading sessions (ex-date inclusive, transition exclusive): {total_intervening:,}",
        "",
        "IMPORTANT INTERPRETATION",
        "- The event register Date is treated as the observed price-scale transition date used by the existing engine.",
        "- An ex-date candidate is extracted only when a date is explicitly attached to an 'ex-date' phrase in Action or Verification.",
        "- No ex-date is invented where the register does not explicitly provide one.",
        "- The intervening-session count identifies rows requiring volume-basis investigation; it does not prove their volume is incorrectly scaled.",
        "- This audit does not independently verify corporate-action notices or legal ex-dates.",
        "- No source data or production adjustment files were modified.",
        "",
        "EVENTS WITH EX-DATE BEFORE PRICE-SCALE TRANSITION",
        "-" * 76,
    ]
    for _, row in mismatches.sort_values(["Price_Scale_Transition_Date", "Symbol"]).iterrows():
        report_lines.append(
            f"{row['Symbol']}: ex-date candidate {row['Explicit_Ex_Date_Candidate']} | "
            f"price transition {row['Price_Scale_Transition_Date']} | "
            f"intervening sessions {int(row['Observed_Intervening_Sessions_ExDate_Inclusive_Transition_Exclusive'])} | "
            f"factor {row['Factor']}"
        )

    report_lines.extend(
        [
            "",
            "EVENT-DATE ROW COVERAGE",
            "-" * 76,
            f"Events with no exact event-symbol row on transition date: {int((audit['Exact_Event_Symbol_Rows_On_Transition_Date'] == 0).sum())}",
            f"Events with no row in ticker family on transition date: {int((audit['Family_Rows_On_Transition_Date'] == 0).sum())}",
            "",
            "OUTPUT FILES",
            "-" * 76,
            audit_file.name,
            detail_file.name,
            report_file.name,
        ]
    )
    report_file.write_text("\n".join(report_lines), encoding="utf-8")

    print("Corporate-action date reconciliation audit complete.")
    print(f"Event rows audited: {len(audit):,}")
    print(f"Events with ex-date before price transition: {len(mismatches):,}")
    print(f"Intervening trading sessions: {total_intervening:,}")
    print(f"Output directory: {output_dir}")
    print("No source data or production adjustment files were modified.")


if __name__ == "__main__":
    main()
