from pathlib import Path
from collections import defaultdict
import zipfile
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data" / "raw" / "nse_bhavcopy"
MANIFEST = BASE / "download_manifest.csv"

REQUIRED = {
    "SYMBOL", "SERIES", "OPEN", "HIGH", "LOW", "CLOSE",
    "TOTTRDQTY", "TIMESTAMP"
}
TARGETS = [
    "ACC", "AMBUJACEM", "BANKBARODA", "BHEL", "CAIRN", "DLF",
    "IDFC", "JINDALSTEL", "JPASSOCIAT", "LUPIN", "NMDC", "PNB",
    "RANBAXY", "TATAPOWER"
]

if not MANIFEST.exists():
    raise FileNotFoundError(f"Manifest not found: {MANIFEST}")

manifest = pd.read_csv(MANIFEST)
print("MANIFEST ROWS:", len(manifest))
print("STATUS COUNTS:")
print(manifest["Status"].value_counts(dropna=False).to_string())

symbol_dates = defaultdict(list)
problems = []
total_eq = 0
total_duplicates = 0
valid_archives = 0

for i, row in manifest.iterrows():
    date_text = str(row["Date"])
    relative = str(row["Filename"]).replace("\\", "/")
    archive_path = ROOT / relative

    try:
        if not archive_path.exists():
            raise FileNotFoundError("Archive file missing")
        if not zipfile.is_zipfile(archive_path):
            raise ValueError("Invalid ZIP")

        with zipfile.ZipFile(archive_path) as z:
            csv_names = [n for n in z.namelist()
                         if n.lower().endswith(".csv")]
            if len(csv_names) != 1:
                raise ValueError(f"Expected one CSV, found {len(csv_names)}")
            data = pd.read_csv(z.open(csv_names[0]))

        missing = REQUIRED - set(data.columns)
        if missing:
            raise ValueError("Missing columns: " + ",".join(sorted(missing)))

        eq = data[data["SERIES"].astype(str).str.strip().eq("EQ")].copy()
        if eq.empty:
            raise ValueError("No EQ records")

        parsed = pd.to_datetime(
            eq["TIMESTAMP"].astype(str).str.strip().str.upper(),
            format="%d-%b-%Y",
            errors="coerce"
        )
        if parsed.isna().any():
            raise ValueError("Unparseable TIMESTAMP values")
        if not parsed.eq(pd.Timestamp(date_text)).all():
            raise ValueError("TIMESTAMP does not match manifest date")

        dup = int(eq.duplicated(["SYMBOL"], keep=False).sum())
        total_duplicates += dup
        if dup:
            problems.append((date_text, f"Duplicate EQ symbol rows: {dup}"))

        symbols = set(eq["SYMBOL"].astype(str).str.strip())
        for symbol in TARGETS:
            if symbol in symbols:
                symbol_dates[symbol].append(date_text)

        total_eq += len(eq)
        valid_archives += 1

    except Exception as exc:
        problems.append((date_text, str(exc)))

    if (i + 1) % 100 == 0 or i + 1 == len(manifest):
        print(f"Audited {i+1}/{len(manifest)} archives")

print("\nARCHIVE AUDIT SUMMARY")
print("Manifest dates:", len(manifest))
print("Valid archives:", valid_archives)
print("Total EQ rows:", total_eq)
print("Duplicate EQ rows detected:", total_duplicates)
print("Problem entries:", len(problems))

print("\nTARGET SYMBOL COVERAGE")
for symbol in TARGETS:
    found = sorted(symbol_dates[symbol])
    print(
        f"{symbol:12s} | sessions={len(found):4d} "
        f"| first={found[0] if found else 'NONE'} "
        f"| last={found[-1] if found else 'NONE'}"
    )

if problems:
    print("\nFIRST 30 PROBLEMS")
    for item in problems[:30]:
        print(item)
else:
    print("\nNo archive-level problems detected.")

print("\nRead-only audit complete. No project files modified.")
