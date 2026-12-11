from pathlib import Path
import pandas as pd
import re

ROOT = Path.cwd()
SCRIPT_CANDIDATES = [
    ROOT / "src" / "adjust_prices_for_corporate_actions.py",
    ROOT / "scripts" / "adjust_prices_for_corporate_actions.py",
]
EVENT_FILE = ROOT / "data" / "processed" / "corporate_action_events.csv"
AUDIT_FILE = ROOT / "data" / "processed" / "corporate_action_adjustment_audit.csv"

print("=" * 90)
print("READ-ONLY CORPORATE ACTION ENGINE INSPECTION")
print("Project:", ROOT)
print("=" * 90)

script_path = next((p for p in SCRIPT_CANDIDATES if p.exists()), None)
if script_path:
    lines = script_path.read_text(encoding="utf-8", errors="replace").splitlines()
    print(f"\nSCRIPT: {script_path.relative_to(ROOT)}")
    print(f"Total lines: {len(lines)}")
    patterns = re.compile(
        r"factor|corporate.action|event|adjust|volume|prev close|prev_close|"
        r"date|symbol|sort_values|groupby|csv|to_csv",
        re.I,
    )
    selected = set()
    for i, line in enumerate(lines):
        if patterns.search(line):
            selected.update(range(max(0, i - 2), min(len(lines), i + 3)))
    print("\nRelevant source lines (line numbers included):")
    for i in sorted(selected):
        print(f"{i+1:04d}: {lines[i]}")
else:
    print("\nADJUSTMENT SCRIPT NOT FOUND at expected paths:")
    for p in SCRIPT_CANDIDATES:
        print(" -", p)

for label, path in [("EVENT REGISTER", EVENT_FILE), ("ADJUSTMENT AUDIT", AUDIT_FILE)]:
    print("\n" + "=" * 90)
    print(label, "-", path)
    if not path.exists():
        print("MISSING")
        continue
    df = pd.read_csv(path)
    print("Rows:", len(df), "| Columns:", list(df.columns))
    for col in ["Symbol", "Action", "Verification", "Status"]:
        if col in df.columns:
            print(f"\n{col} counts:")
            print(df[col].fillna("<blank>").astype(str).value_counts().to_string())
    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        print("\nDate range:", df["Date"].min(), "to", df["Date"].max())
    if "Symbol" in df.columns:
        sym = df["Symbol"].astype(str).str.upper().str.replace(r"[^A-Z0-9]", "", regex=True)
        mask = sym.str.contains(r"BHEL|TATAPOWER|TATAPOW|BHARATHEAVY", regex=True)
        print("\nBHEL/Tata Power-related rows:", int(mask.sum()))
        if mask.any():
            print(df.loc[mask].to_string(index=False))
    print("\nFull register:")
    print(df.to_string(index=False, max_rows=150))

print("\nRead-only inspection complete. No files modified.")
