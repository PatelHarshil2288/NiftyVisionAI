from pathlib import Path
from datetime import datetime
import csv
import io
import time
import zipfile

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "raw" / "NIFTY50_all.csv"
OUT = ROOT / "data" / "raw" / "nse_bhavcopy"
MANIFEST = OUT / "download_manifest.csv"

START, END = "2010-01-01", "2013-12-31"
REQUIRED = {"SYMBOL", "SERIES", "OPEN", "HIGH", "LOW", "CLOSE",
            "TOTTRDQTY", "TIMESTAMP"}

OUT.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(SOURCE, usecols=["Date"])
dates = sorted(pd.to_datetime(df["Date"], errors="coerce").dropna().loc[
    lambda s: s.between(START, END)
].dt.normalize().unique())

new_manifest = not MANIFEST.exists()
session = requests.Session()
session.headers.update({
    "User-Agent": "Mozilla/5.0",
    "Referer": "https://www.nseindia.com/"
})

counts = {"DOWNLOADED": 0, "EXISTING_VALID": 0, "FAILED": 0}

with MANIFEST.open("a", newline="", encoding="utf-8") as fh:
    writer = csv.writer(fh)
    if new_manifest:
        writer.writerow(["Date", "Status", "HTTP", "Bytes",
                         "EQ_Records", "Unique_Symbols", "Filename", "Error"])

    for i, value in enumerate(dates, 1):
        day = pd.Timestamp(value).to_pydatetime()
        name = f"cm{day.strftime('%d%b%Y').upper()}bhav.csv.zip"
        folder = OUT / str(day.year)
        folder.mkdir(exist_ok=True)
        target = folder / name

        if target.exists() and zipfile.is_zipfile(target):
            status, http, size, eq_count, symbols, error = (
                "EXISTING_VALID", 200, target.stat().st_size, "", "", ""
            )
            counts[status] += 1
        else:
            url = (
                "https://nsearchives.nseindia.com/content/historical/"
                f"EQUITIES/{day.year}/{day.strftime('%b').upper()}/{name}"
            )
            status, http, size, eq_count, symbols, error = (
                "FAILED", "", 0, "", "", ""
            )

            for attempt in range(3):
                try:
                    response = session.get(url, timeout=30)
                    http, size = response.status_code, len(response.content)

                    if response.status_code != 200:
                        error = f"HTTP {response.status_code}"
                        if response.status_code in (429, 500, 502, 503, 504):
                            time.sleep(3 * (attempt + 1))
                            continue
                        break

                    buffer = io.BytesIO(response.content)
                    if not zipfile.is_zipfile(buffer):
                        error = "Invalid ZIP"
                        break

                    with zipfile.ZipFile(buffer) as archive:
                        csv_names = [n for n in archive.namelist()
                                     if n.lower().endswith(".csv")]
                        if not csv_names:
                            error = "ZIP contains no CSV"
                            break
                        data = pd.read_csv(archive.open(csv_names[0]))

                    missing = REQUIRED - set(data.columns)
                    if missing:
                        error = "Missing columns: " + ",".join(sorted(missing))
                        break

                    eq = data[data["SERIES"].astype(str).str.strip().eq("EQ")]
                    if eq.empty:
                        error = "No EQ records"
                        break

                    temp = target.with_suffix(target.suffix + ".tmp")
                    temp.write_bytes(response.content)
                    temp.replace(target)

                    status = "DOWNLOADED"
                    eq_count = len(eq)
                    symbols = eq["SYMBOL"].nunique()
                    error = ""
                    break

                except Exception as exc:
                    error = repr(exc)
                    if attempt < 2:
                        time.sleep(2 * (attempt + 1))

            counts[status] += 1

        writer.writerow([day.strftime("%Y-%m-%d"), status, http, size,
                         eq_count, symbols, str(target.relative_to(ROOT)), error])
        fh.flush()

        if i % 50 == 0 or i == len(dates):
            print(f"{i}/{len(dates)} | downloaded={counts['DOWNLOADED']} "
                  f"| existing={counts['EXISTING_VALID']} "
                  f"| failed={counts['FAILED']}")

        time.sleep(0.8)

print("\nRECOVERY DOWNLOAD SUMMARY")
print("Calendar dates:", len(dates))
print("Downloaded:", counts["DOWNLOADED"])
print("Already valid:", counts["EXISTING_VALID"])
print("Failed:", counts["FAILED"])
print("Archive folder:", OUT)
print("Manifest:", MANIFEST)
print("Original raw and processed project files were not modified.")
