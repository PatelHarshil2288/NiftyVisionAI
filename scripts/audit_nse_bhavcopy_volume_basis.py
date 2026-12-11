from __future__ import annotations

import io
import time
import zipfile
from pathlib import Path

import pandas as pd
import requests


ROOT = Path(__file__).resolve().parent.parent
CLEANED_FILE = ROOT / "data" / "processed" / "nifty50_cleaned.csv"
OUTPUT_DIR = ROOT / "data" / "processed" / "corporate_action_nse_volume_source_audit"

# These are the 21 observed security/date rows from the seven date mismatches:
# official ex-date inclusive through the price-scale transition date.
TARGETS = [
    ("SUNPHARMA", "2000-03-06"),
    ("SUNPHARMA", "2000-03-07"),
    ("SUNPHARMA", "2000-03-08"),
    ("HINDLEVER", "2000-07-03"),
    ("HINDLEVER", "2000-07-04"),
    ("HINDLEVER", "2000-07-05"),
    ("HCLTECH", "2000-11-27"),
    ("HCLTECH", "2000-11-28"),
    ("HCLTECH", "2000-11-29"),
    ("BPCL", "2000-12-18"),
    ("BPCL", "2000-12-19"),
    ("BPCL", "2000-12-20"),
    ("HEROHONDA", "2001-03-12"),
    ("HEROHONDA", "2001-03-13"),
    ("HEROHONDA", "2001-03-14"),
    ("DRREDDY", "2001-10-10"),
    ("DRREDDY", "2001-10-11"),
    ("DRREDDY", "2001-10-12"),
    ("DRREDDY", "2001-10-15"),
    ("CIPLA", "2004-05-11"),
    ("CIPLA", "2004-05-12"),
]

NSE_HOSTS = [
    "https://nsearchives.nseindia.com",
    "https://archives.nseindia.com",
]

COLUMN_CANDIDATES = {
    "SYMBOL": ["SYMBOL"],
    "SERIES": ["SERIES"],
    "OPEN": ["OPEN"],
    "HIGH": ["HIGH"],
    "LOW": ["LOW"],
    "CLOSE": ["CLOSE"],
    "LAST": ["LAST"],
    "PREVCLOSE": ["PREVCLOSE", "PREV_CLOSE"],
    "TOTTRDQTY": ["TOTTRDQTY", "TOTTRDQTY", "TOTTRD_QTY"],
    "TOTTRDVAL": ["TOTTRDVAL", "TOTTRD_VAL"],
}


def normalized_columns(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame.columns = [
        str(col).replace("\ufeff", "").strip().upper().replace(" ", "").replace("_", "")
        for col in frame.columns
    ]
    return frame


def get_column(frame: pd.DataFrame, candidates: list[str]) -> str | None:
    normalized = {str(col).upper().replace("_", ""): col for col in frame.columns}
    for candidate in candidates:
        key = candidate.upper().replace("_", "")
        if key in normalized:
            return normalized[key]
    return None


def archive_url(date: pd.Timestamp, host: str) -> str:
    year = date.strftime("%Y")
    month = date.strftime("%b").upper()
    day = date.strftime("%d")
    filename = f"cm{day}{month}{year}bhav.csv.zip"
    return f"{host}/content/historical/EQUITIES/{year}/{month}/{filename}"


def download_bhavcopy(session: requests.Session, date: pd.Timestamp):
    errors = []
    for host in NSE_HOSTS:
        url = archive_url(date, host)
        try:
            response = session.get(url, timeout=35)
            if response.status_code != 200:
                errors.append(f"{response.status_code} from {url}")
                continue
            content = response.content
            if not content.startswith(b"PK"):
                errors.append(f"Non-ZIP response from {url}")
                continue
            with zipfile.ZipFile(io.BytesIO(content)) as zf:
                csv_names = [name for name in zf.namelist() if name.lower().endswith(".csv")]
                if not csv_names:
                    errors.append(f"No CSV inside archive from {url}")
                    continue
                with zf.open(csv_names[0]) as handle:
                    frame = pd.read_csv(handle, low_memory=False)
            return normalized_columns(frame), url, ""
        except Exception as exc:
            errors.append(f"{type(exc).__name__} from {url}: {exc}")
    return None, "", " | ".join(errors)


def numeric(value):
    return pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]


def close_enough(a, b, abs_tol=0.011, rel_tol=1e-6):
    if pd.isna(a) or pd.isna(b):
        return False
    return abs(float(a) - float(b)) <= max(abs_tol, rel_tol * max(abs(float(a)), abs(float(b))))


def main():
    if not CLEANED_FILE.exists():
        raise FileNotFoundError(f"Cleaned dataset not found: {CLEANED_FILE}")

    cleaned = pd.read_csv(CLEANED_FILE, low_memory=False)
    cleaned["Date"] = pd.to_datetime(cleaned["Date"], errors="coerce")
    cleaned["Symbol"] = cleaned["Symbol"].astype(str).str.strip().str.upper()

    required = {"Date", "Symbol", "Open", "High", "Low", "Close", "Last", "Prev Close", "Volume", "Turnover"}
    missing = required - set(cleaned.columns)
    if missing:
        raise ValueError(f"Cleaned dataset missing required columns: {sorted(missing)}")

    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Referer": "https://www.nseindia.com/",
        }
    )
    # Prime a normal NSE session before requesting archive files.
    try:
        session.get("https://www.nseindia.com/", timeout=25)
    except requests.RequestException:
        pass

    results = []
    download_log = []
    cache = {}

    for symbol, date_text in TARGETS:
        date = pd.Timestamp(date_text)
        key = date.strftime("%Y-%m-%d")

        if key not in cache:
            bhav, source_url, error = download_bhavcopy(session, date)
            cache[key] = (bhav, source_url, error)
            time.sleep(0.7)

        bhav, source_url, download_error = cache[key]

        local_rows = cleaned[
            (cleaned["Symbol"] == symbol) & (cleaned["Date"] == date)
        ]
        local = local_rows.iloc[0] if len(local_rows) == 1 else None

        row = {
            "Date": key,
            "Symbol": symbol,
            "NSE_Archive_Status": "DOWNLOADED" if bhav is not None else "DOWNLOAD_FAILED",
            "NSE_Source_URL": source_url,
            "Local_Matching_Rows": len(local_rows),
            "NSE_Matching_EQ_Rows": 0,
            "Volume_Local": numeric(local["Volume"]) if local is not None else pd.NA,
            "Volume_NSE": pd.NA,
            "Volume_Exact_Match": False,
            "Open_Local": numeric(local["Open"]) if local is not None else pd.NA,
            "Open_NSE": pd.NA,
            "High_Local": numeric(local["High"]) if local is not None else pd.NA,
            "High_NSE": pd.NA,
            "Low_Local": numeric(local["Low"]) if local is not None else pd.NA,
            "Low_NSE": pd.NA,
            "Close_Local": numeric(local["Close"]) if local is not None else pd.NA,
            "Close_NSE": pd.NA,
            "Last_Local": numeric(local["Last"]) if local is not None else pd.NA,
            "Last_NSE": pd.NA,
            "Prev_Close_Local": numeric(local["Prev Close"]) if local is not None else pd.NA,
            "Prev_Close_NSE": pd.NA,
            "Turnover_Local": numeric(local["Turnover"]) if local is not None else pd.NA,
            "Turnover_NSE": pd.NA,
            "Local_Turnover_Divided_By_NSE": pd.NA,
            "Price_Fields_Match": False,
            "Download_Error": download_error,
        }

        if bhav is not None:
            symbol_col = get_column(bhav, ["SYMBOL"])
            series_col = get_column(bhav, ["SERIES"])
            if symbol_col is None:
                row["Download_Error"] = "Downloaded CSV has no SYMBOL column"
            else:
                matched = bhav[bhav[symbol_col].astype(str).str.strip().str.upper() == symbol]
                if series_col is not None:
                    eq = matched[matched[series_col].astype(str).str.strip().str.upper() == "EQ"]
                    if len(eq):
                        matched = eq

                row["NSE_Matching_EQ_Rows"] = len(matched)
                if len(matched) == 1:
                    nse = matched.iloc[0]
                    mapping = {
                        "OPEN": "Open",
                        "HIGH": "High",
                        "LOW": "Low",
                        "CLOSE": "Close",
                        "LAST": "Last",
                        "PREVCLOSE": "Prev Close",
                        "TOTTRDQTY": "Volume",
                        "TOTTRDVAL": "Turnover",
                    }
                    nse_values = {}
                    for nse_key, local_key in mapping.items():
                        candidates = [nse_key]
                        if nse_key == "PREVCLOSE":
                            candidates.append("PREV_CLOSE")
                        col = get_column(bhav, candidates)
                        nse_values[local_key] = numeric(nse[col]) if col is not None else pd.NA

                    for local_key, value in nse_values.items():
                        row[f"{local_key.replace(' ', '_')}_NSE"] = value

                    if local is not None and pd.notna(nse_values["Volume"]):
                        row["Volume_Exact_Match"] = (
                            float(numeric(local["Volume"])) == float(nse_values["Volume"])
                        )

                    price_pairs = [
                        ("Open", "Open_Local", "Open_NSE"),
                        ("High", "High_Local", "High_NSE"),
                        ("Low", "Low_Local", "Low_NSE"),
                        ("Close", "Close_Local", "Close_NSE"),
                        ("Last", "Last_Local", "Last_NSE"),
                        ("Prev Close", "Prev_Close_Local", "Prev_Close_NSE"),
                    ]
                    checks = []
                    for _, local_field, nse_field in price_pairs:
                        checks.append(close_enough(row[local_field], row[nse_field]))
                    row["Price_Fields_Match"] = bool(all(checks))

                    if pd.notna(row["Turnover_NSE"]) and float(row["Turnover_NSE"]) != 0:
                        row["Local_Turnover_Divided_By_NSE"] = (
                            float(row["Turnover_Local"]) / float(row["Turnover_NSE"])
                            if pd.notna(row["Turnover_Local"])
                            else pd.NA
                        )

        results.append(row)

    result = pd.DataFrame(results)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    result_file = OUTPUT_DIR / "nse_bhavcopy_volume_reconciliation.csv"
    log_file = OUTPUT_DIR / "nse_bhavcopy_download_log.csv"
    report_file = OUTPUT_DIR / "nse_bhavcopy_volume_reconciliation_report.txt"

    result.to_csv(result_file, index=False)

    for date_text, (bhav, url, error) in cache.items():
        download_log.append(
            {
                "Date": date_text,
                "Status": "DOWNLOADED" if bhav is not None else "FAILED",
                "Source_URL": url,
                "Error": error,
            }
        )
    pd.DataFrame(download_log).to_csv(log_file, index=False)

    downloaded = int((result["NSE_Archive_Status"] == "DOWNLOADED").sum())
    exact_volume = int(result["Volume_Exact_Match"].sum())
    exact_prices = int(result["Price_Fields_Match"].sum())
    rows_with_nse = int((result["NSE_Matching_EQ_Rows"] == 1).sum())
    turnover_ratios = pd.to_numeric(result["Local_Turnover_Divided_By_NSE"], errors="coerce").dropna()

    report = [
        "NSE BHAVCOPY VOLUME SOURCE RECONCILIATION",
        "=" * 76,
        f"Target security/date observations: {len(TARGETS)}",
        f"Daily archive dates requested: {len(TARGETS) - (len(TARGETS) - len(cache)) if False else len(cache)}",
        f"Archive dates downloaded: {downloaded and len([x for x in cache.values() if x[0] is not None]) or 0}",
        f"Target observations with one NSE row: {rows_with_nse}",
        f"Exact local-vs-NSE Volume matches: {exact_volume}",
        f"Full price-field matches (six fields): {exact_prices}",
        "",
        "INTERPRETATION",
        "- Exact Volume matches establish that the local raw volume agrees with the NSE bhavcopy for that date.",
        "- They do not alone determine the correct adjusted-volume multiplier; the official ex-date and share-count basis must also be established.",
        "- Local Turnover may have a known scale issue. The ratio is reported diagnostically and is not used to decide volume factors.",
        "- Missing archives or missing NSE rows remain unresolved; no values are imputed.",
        "- This script downloads source archives and writes new audit outputs only. It does not modify the cleaned dataset or production adjustment files.",
        "",
        "OUTPUT FILES",
        result_file.name,
        log_file.name,
        report_file.name,
    ]
    if len(turnover_ratios):
        report.extend(
            [
                "",
                f"Median Local Turnover / NSE Turnover ratio: {turnover_ratios.median():.8g}",
                f"Minimum ratio: {turnover_ratios.min():.8g}",
                f"Maximum ratio: {turnover_ratios.max():.8g}",
            ]
        )
    report_file.write_text("\n".join(report), encoding="utf-8")

    print("NSE bhavcopy volume source reconciliation complete.")
    print(f"Target observations: {len(TARGETS)}")
    print(f"Daily archives downloaded: {len([x for x in cache.values() if x[0] is not None])} / {len(cache)}")
    print(f"Target observations with one NSE row: {rows_with_nse}")
    print(f"Exact Volume matches: {exact_volume}")
    print(f"Full six-field price matches: {exact_prices}")
    print(f"Output directory: {OUTPUT_DIR}")
    print("No source data or production adjustment files were modified.")


if __name__ == "__main__":
    main()
