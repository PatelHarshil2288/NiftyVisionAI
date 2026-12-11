from pathlib import Path
import zipfile
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data" / "raw" / "nse_bhavcopy"
MANIFEST = BASE / "download_manifest.csv"
OUTPUT = BASE / "missing_constituents_2010_2013_raw.csv"
AUDIT = BASE / "missing_constituents_2010_2013_audit.csv"

TARGETS = {
    "ACC", "AMBUJACEM", "BANKBARODA", "BHEL", "CAIRN", "DLF",
    "IDFC", "JINDALSTEL", "JPASSOCIAT", "LUPIN", "NMDC", "PNB",
    "RANBAXY", "TATAPOWER"
}

# ISIN is optional: older NSE bhavcopy layouts may not contain it.
REQUIRED = {
    "SYMBOL", "SERIES", "OPEN", "HIGH", "LOW", "CLOSE",
    "PREVCLOSE", "TOTTRDQTY", "TOTTRDVAL", "TIMESTAMP"
}

if OUTPUT.exists() or AUDIT.exists():
    raise FileExistsError(
        "Staging output already exists. Nothing overwritten. "
        "Rename/archive existing output before rerunning."
    )

manifest = pd.read_csv(MANIFEST)
if len(manifest) != 1000:
    raise ValueError(f"Expected 1000 manifest rows, found {len(manifest)}")
if not manifest["Status"].eq("DOWNLOADED").all():
    raise ValueError("Manifest contains non-DOWNLOADED statuses")

parts = []
for i, row in manifest.iterrows():
    archive_path = ROOT / str(row["Filename"])
    date_text = str(row["Date"])

    with zipfile.ZipFile(archive_path) as z:
        csv_name = next(
            n for n in z.namelist() if n.lower().endswith(".csv")
        )
        data = pd.read_csv(z.open(csv_name))

    missing = REQUIRED - set(data.columns)
    if missing:
        raise ValueError(
            f"{date_text}: missing required columns {sorted(missing)}"
        )

    if "ISIN" not in data.columns:
        data["ISIN"] = pd.NA

    eq = data[
        data["SERIES"].astype(str).str.strip().eq("EQ")
        & data["SYMBOL"].astype(str).str.strip().isin(TARGETS)
    ].copy()

    eq["SOURCE_DATE"] = date_text
    eq["SOURCE_ARCHIVE"] = str(archive_path.relative_to(ROOT))
    parts.append(eq)

    if (i + 1) % 100 == 0:
        print(f"Extracted from {i+1}/1000 archives")

staged = pd.concat(parts, ignore_index=True)

staged["SOURCE_DATE"] = pd.to_datetime(staged["SOURCE_DATE"])
staged["TIMESTAMP_PARSED"] = pd.to_datetime(
    staged["TIMESTAMP"].astype(str).str.strip().str.upper(),
    format="%d-%b-%Y",
    errors="coerce"
)

if staged["TIMESTAMP_PARSED"].isna().any():
    raise ValueError("Some extracted NSE timestamps could not be parsed")

if not staged["SOURCE_DATE"].eq(staged["TIMESTAMP_PARSED"]).all():
    raise ValueError("Source date and NSE TIMESTAMP mismatch")

duplicates = staged.duplicated(["SOURCE_DATE", "SYMBOL"], keep=False)
if duplicates.any():
    raise ValueError(
        "Duplicate symbol/date rows found:\n"
        + staged.loc[duplicates, ["SOURCE_DATE", "SYMBOL"]]
          .to_string(index=False)
    )

counts = staged.groupby("SYMBOL").agg(
    rows=("SOURCE_DATE", "size"),
    first_date=("SOURCE_DATE", "min"),
    last_date=("SOURCE_DATE", "max"),
    unique_dates=("SOURCE_DATE", "nunique"),
    unique_isins=("ISIN", "nunique")
).reset_index()

missing_symbols = TARGETS - set(counts["SYMBOL"])
if missing_symbols:
    raise ValueError(f"Target symbols missing: {sorted(missing_symbols)}")

if len(staged) != 14000:
    raise ValueError(
        f"Expected 14,000 rows (14 symbols x 1,000 dates), "
        f"found {len(staged)}. Inspect before saving."
    )

price_cols = [
    "OPEN", "HIGH", "LOW", "CLOSE", "PREVCLOSE", "TOTTRDQTY"
]
for col in price_cols:
    staged[col] = pd.to_numeric(staged[col], errors="coerce")
    if staged[col].isna().any():
        raise ValueError(f"Null/non-numeric values in {col}")

counts.to_csv(AUDIT, index=False)
staged.to_csv(OUTPUT, index=False)

print("\nSTAGING EXTRACTION COMPLETE")
print("Rows:", len(staged))
print("Symbols:", staged["SYMBOL"].nunique())
print(
    "Unique symbol/date pairs:",
    staged[["SOURCE_DATE", "SYMBOL"]].drop_duplicates().shape[0]
)
print("Duplicate symbol/date rows:", int(duplicates.sum()))
print("\nPer-symbol audit:")
print(counts.to_string(index=False))
print("\nRows with ISIN unavailable:", int(staged["ISIN"].isna().sum()))
print("Raw staging file:", OUTPUT)
print("Per-symbol audit file:", AUDIT)
print(
    "\nOriginal NSE ZIPs, original raw data, adjusted data "
    "and production outputs were not modified."
)
