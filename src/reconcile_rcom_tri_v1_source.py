
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

SOURCE_FILE = (
    ROOT / "data/processed/recovered_nse_audit/"
    "rcom_combined_validated_v2/rcom_historical_validated.csv"
)

TRI_FILE = (
    ROOT / "data/processed/recovered_nse_audit/"
    "rcom_total_return_v1/rcom_total_return_index.csv"
)

OUTPUT_DIR = (
    ROOT / "data/processed/recovered_nse_audit/"
    "rcom_tri_v1_source_reconciliation"
)

KEYS = ["Date", "Symbol", "Series"]

PRICE_FIELDS = ["Prev Close", "Close"]


def main():
    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Output directory already exists: {OUTPUT_DIR}"
        )

    source = pd.read_csv(SOURCE_FILE)
    tri = pd.read_csv(TRI_FILE)

    source["Date"] = pd.to_datetime(
        source["Date"], errors="coerce"
    )
    tri["Date"] = pd.to_datetime(
        tri["Date"], errors="coerce"
    )

    results = []

    def record(check, passed, detail):
        results.append({
            "Check": check,
            "Status": "PASS" if passed else "FAIL",
            "Detail": str(detail),
        })
        print(
            f"[{'PASS' if passed else 'FAIL'}] "
            f"{check}: {detail}"
        )

    print("=" * 65)
    print("RCOM TRI V1 SOURCE RECONCILIATION")
    print("=" * 65)

    record(
        "Source rows",
        len(source) == 2558,
        len(source),
    )

    record(
        "TRI rows",
        len(tri) == 2558,
        len(tri),
    )

    record(
        "Source keys unique",
        not source.duplicated(KEYS).any(),
        f"Duplicates={source.duplicated(KEYS).sum()}",
    )

    record(
        "TRI keys unique",
        not tri.duplicated(KEYS).any(),
        f"Duplicates={tri.duplicated(KEYS).sum()}",
    )

    merged = source.merge(
        tri,
        on=KEYS,
        how="outer",
        suffixes=("_source", "_tri"),
        indicator=True,
        validate="one_to_one",
    )

    unmatched_source = int(
        (merged["_merge"] == "left_only").sum()
    )
    unmatched_tri = int(
        (merged["_merge"] == "right_only").sum()
    )

    record(
        "Source rows matched",
        unmatched_source == 0,
        f"Unmatched source rows={unmatched_source}",
    )

    record(
        "TRI rows matched",
        unmatched_tri == 0,
        f"Unmatched TRI rows={unmatched_tri}",
    )

    field_results = []

    for field in PRICE_FIELDS:
        left = pd.to_numeric(
            merged[f"{field}_source"], errors="coerce"
        )
        right = pd.to_numeric(
            merged[f"{field}_tri"], errors="coerce"
        )

        both_missing = left.isna() & right.isna()
        one_missing = left.isna() ^ right.isna()

        difference = (left - right).abs()
        mismatch = (
            (~both_missing)
            & (
                one_missing
                | (difference > 1e-12)
            )
        )

        mismatch_count = int(mismatch.sum())

        field_results.append({
            "Field": field,
            "Source_Missing": int(left.isna().sum()),
            "TRI_Missing": int(right.isna().sum()),
            "Mismatch_Count": mismatch_count,
            "Max_Absolute_Difference": (
                float(difference.max())
                if difference.notna().any()
                else None
            ),
            "Status": (
                "PASS" if mismatch_count == 0 else "FAIL"
            ),
        })

        record(
            f"{field} source reconciliation",
            mismatch_count == 0,
            f"Mismatches={mismatch_count}",
        )

    # Audit source-only fields separately.
    source_only_fields = [
        column for column in source.columns
        if column not in KEYS + PRICE_FIELDS
    ]

    source_profile = []

    for field in source_only_fields:
        source_profile.append({
            "Field": field,
            "Rows": len(source),
            "Missing_Values": int(source[field].isna().sum()),
            "Unique_Values": int(source[field].nunique()),
            "Status": "SOURCE_ONLY_NOT_RETAINED_IN_TRI",
        })

    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)

    pd.DataFrame(results).to_csv(
        OUTPUT_DIR / "reconciliation_checks.csv",
        index=False,
    )

    pd.DataFrame(field_results).to_csv(
        OUTPUT_DIR / "price_field_reconciliation.csv",
        index=False,
    )

    pd.DataFrame(source_profile).to_csv(
        OUTPUT_DIR / "source_only_field_profile.csv",
        index=False,
    )

    failed = sum(
        result["Status"] == "FAIL"
        for result in results
    )

    print("\n" + "=" * 65)
    print("RECONCILIATION SUMMARY")
    print("=" * 65)
    print(f"Checks: {len(results)}")
    print(f"Passed: {len(results) - failed}")
    print(f"Failed: {failed}")
    print(f"Result: {'PASSED' if failed == 0 else 'FAILED'}")
    print(f"Output: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

