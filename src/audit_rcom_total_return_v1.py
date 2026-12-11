
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

INPUT_DIR = (
    ROOT / "data/processed/recovered_nse_audit/"
    "rcom_combined_validated_v2"
)

TRI_DIR = (
    ROOT / "data/processed/recovered_nse_audit/"
    "rcom_total_return_v1"
)

OUTPUT_DIR = (
    ROOT / "data/processed/recovered_nse_audit/"
    "rcom_total_return_v1_independent_audit"
)

INPUT_FILE = INPUT_DIR / "rcom_historical_validated.csv"
DIVIDEND_FILE = INPUT_DIR / "rcom_dividend_register.csv"
INDEX_FILE = TRI_DIR / "rcom_total_return_index.csv"
SUMMARY_FILE = TRI_DIR / "rcom_total_return_summary.json"


def check(name, condition, detail=""):
    status = bool(condition)
    results.append({
        "Check": name,
        "Status": "PASS" if status else "FAIL",
        "Detail": str(detail),
    })
    print(
        f"[{'PASS' if status else 'FAIL'}] "
        f"{name}: {detail}"
    )


def main():
    global results
    results = []

    print("=" * 65)
    print("RCOM TRI V1 - INDEPENDENT STRUCTURAL AUDIT")
    print("=" * 65)

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Audit output already exists: {OUTPUT_DIR}"
        )

    for path in [
        INPUT_FILE,
        DIVIDEND_FILE,
        INDEX_FILE,
        SUMMARY_FILE,
    ]:
        if not path.is_file():
            raise FileNotFoundError(path)

    prices = pd.read_csv(INPUT_FILE)
    dividends = pd.read_csv(DIVIDEND_FILE)
    index = pd.read_csv(INDEX_FILE)

    with open(SUMMARY_FILE, "r", encoding="utf-8") as file:
        summary = json.load(file)

    prices["Date"] = pd.to_datetime(
        prices["Date"], errors="coerce"
    )
    dividends["Ex_Date"] = pd.to_datetime(
        dividends["Ex_Date"], errors="coerce"
    )
    index["Date"] = pd.to_datetime(
        index["Date"], errors="coerce"
    )

    numeric_columns = [
        "Close", "Prev Close", "Dividend_Per_Share",
        "Price_Return", "Total_Return",
        "Price_Index", "Total_Return_Index",
        "Price_Drawdown", "Total_Return_Drawdown",
    ]

    for column in numeric_columns:
        index[column] = pd.to_numeric(
            index[column], errors="coerce"
        )

    prices = prices.sort_values("Date").reset_index(drop=True)
    index = index.reset_index(drop=True)

    check(
        "Input/output row count",
        len(prices) == len(index),
        f"Input={len(prices)}, Output={len(index)}",
    )

    check(
        "Expected observation count",
        len(index) == 2558,
        f"Observations={len(index)}",
    )

    check(
        "Date values valid",
        prices["Date"].notna().all()
        and index["Date"].notna().all(),
    )

    check(
        "Output dates unique",
        index["Date"].is_unique,
        f"Unique dates={index['Date'].nunique()}",
    )

    check(
        "Output dates sorted",
        index["Date"].is_monotonic_increasing,
    )

    check(
        "Input/output dates match",
        prices["Date"].equals(index["Date"]),
    )

    check(
        "Output symbol is RCOM",
        set(index["Symbol"].dropna()) == {"RCOM"},
    )

    check(
        "No missing numeric output values",
        index[numeric_columns].notna().all().all(),
    )

    check(
        "All numeric output values finite",
        np.isfinite(index[numeric_columns].to_numpy()).all(),
    )

    check(
        "Close and previous close positive",
        (index["Close"] > 0).all()
        and (index["Prev Close"] > 0).all(),
    )

    # Independently reconstruct dividend mapping.
    dividend_map = (
        dividends.groupby("Ex_Date")["Dividend_Per_Share"]
        .sum()
    )

    expected_dividends = (
        prices["Date"].map(dividend_map).fillna(0.0)
    )

    actual_dividends = pd.to_numeric(
        index["Dividend_Per_Share"], errors="coerce"
    )

    check(
        "Dividend amounts match register",
        np.allclose(
            actual_dividends,
            expected_dividends,
            rtol=0,
            atol=1e-12,
        ),
    )

    check(
        "Dividend event count",
        int((expected_dividends > 0).sum()) == 3,
        f"Events={(expected_dividends > 0).sum()}",
    )

    # Independently reconstruct daily returns.
    expected_price_returns = (
        index["Close"] / index["Prev Close"] - 1
    )

    expected_total_returns = (
        (index["Close"] + expected_dividends)
        / index["Prev Close"] - 1
    )

    expected_price_returns.iloc[0] = 0.0
    expected_total_returns.iloc[0] = 0.0

    check(
        "Price returns independently reproduced",
        np.allclose(
            index["Price_Return"],
            expected_price_returns,
            rtol=0,
            atol=1e-12,
        ),
    )

    check(
        "Total returns independently reproduced",
        np.allclose(
            index["Total_Return"],
            expected_total_returns,
            rtol=0,
            atol=1e-12,
        ),
    )

    # Independently reconstruct both indexes.
    expected_price_index = (
        100 * (1 + expected_price_returns).cumprod()
    )

    expected_total_index = (
        100 * (1 + expected_total_returns).cumprod()
    )

    check(
        "Price index independently reproduced",
        np.allclose(
            index["Price_Index"],
            expected_price_index,
            rtol=0,
            atol=1e-10,
        ),
    )

    check(
        "Total return index independently reproduced",
        np.allclose(
            index["Total_Return_Index"],
            expected_total_index,
            rtol=0,
            atol=1e-10,
        ),
    )

    # Independently reconstruct drawdowns.
    expected_price_drawdown = (
        expected_price_index
        / expected_price_index.cummax() - 1
    )

    expected_total_drawdown = (
        expected_total_index
        / expected_total_index.cummax() - 1
    )

    check(
        "Price drawdowns independently reproduced",
        np.allclose(
            index["Price_Drawdown"],
            expected_price_drawdown,
            rtol=0,
            atol=1e-10,
        ),
    )

    check(
        "Total return drawdowns independently reproduced",
        np.allclose(
            index["Total_Return_Drawdown"],
            expected_total_drawdown,
            rtol=0,
            atol=1e-10,
        ),
    )

    check(
        "Initial index values equal 100",
        np.isclose(index["Price_Index"].iloc[0], 100)
        and np.isclose(
            index["Total_Return_Index"].iloc[0], 100
        ),
    )

    check(
        "TRI is not below price index",
        (
            index["Total_Return_Index"]
            >= index["Price_Index"] - 1e-10
        ).all(),
    )

    # Compare independently reconstructed outputs with summary.
    check(
        "Summary observation count matches",
        summary["observations"] == len(index),
    )

    check(
        "Summary dividend event count matches",
        summary["dividend_events"]
        == int((expected_dividends > 0).sum()),
    )

    check(
        "Summary dividend total matches",
        np.isclose(
            summary["total_dividend_per_share"],
            expected_dividends.sum(),
        ),
    )

    check(
        "Summary final price index matches",
        np.isclose(
            summary["price_index_final"],
            expected_price_index.iloc[-1],
            atol=1e-10,
        ),
    )

    check(
        "Summary final TRI matches",
        np.isclose(
            summary["total_return_index_final"],
            expected_total_index.iloc[-1],
            atol=1e-10,
        ),
    )

    check(
        "Summary provisional status retained",
        summary["status"] == "PROVISIONAL_RESEARCH_TRI",
    )

    check(
        "Summary identifies unverified record dates",
        summary["dividend_record_dates_verified"] is False,
    )

    # Preserve the audit independently.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)

    report = pd.DataFrame(results)
    report.to_csv(
        OUTPUT_DIR / "rcom_tri_independent_audit.csv",
        index=False,
    )

    passed = sum(r["Status"] == "PASS" for r in results)
    failed = sum(r["Status"] == "FAIL" for r in results)

    final_summary = {
        "dataset": "RCOM TRI V1 independent structural audit",
        "checks_total": len(results),
        "checks_passed": passed,
        "checks_failed": failed,
        "audit_result": "PASSED" if failed == 0 else "FAILED",
    }

    with open(
        OUTPUT_DIR / "audit_summary.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(final_summary, file, indent=4)

    print("\n" + "=" * 65)
    print("INDEPENDENT AUDIT SUMMARY")
    print("=" * 65)
    print(json.dumps(final_summary, indent=4))
    print(f"\nAudit output: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

