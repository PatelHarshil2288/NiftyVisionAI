from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FILE = ROOT / "data" / "processed" / "event_review.csv"


def main():
    df = pd.read_csv(FILE)
    df["Date"] = pd.to_datetime(df["Date"]).dt.strftime("%Y-%m-%d")

    mask = (df["Symbol"] == "CIPLA") & (df["Date"] == "2004-05-12")

    if not mask.any():
        print("CIPLA event row not found.")
        return

    df.loc[mask, "Verification_Status"] = (
        "Verified - split confirmed; event date offset"
    )
    df.loc[mask, "Possible_Adjustment_Class"] = (
        "Verified 5:1 split - date mismatch"
    )
    df.loc[mask, "Review_Notes"] = (
        "Cipla 5:1 split ex-date was 2004-05-11. "
        "Dataset price discontinuity occurs on 2004-05-12, "
        "the next trading day. Preserve the original row date; "
        "do not automatically adjust prices."
    )

    df.to_csv(FILE, index=False)
    print("CIPLA marked verified with date mismatch documented.")
    print(f"Saved: {FILE}")


if __name__ == "__main__":
    main()