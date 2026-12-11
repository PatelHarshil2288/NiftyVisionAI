from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FILE = ROOT / "data" / "raw" / "nse_bhavcopy" / "missing_constituents_2010_2013_raw.csv"

df = pd.read_csv(FILE)
df["SOURCE_DATE"] = pd.to_datetime(df["SOURCE_DATE"], errors="coerce")
df["ISIN"] = df["ISIN"].fillna("").astype(str).str.strip()
df.loc[df["ISIN"].isin(["", "nan", "None"]), "ISIN"] = ""

print("ISIN IDENTITY TRANSITION AUDIT")
print("=" * 65)
print("Total rows:", len(df))
print("Rows with ISIN:", int(df["ISIN"].ne("").sum()))
print("Rows without ISIN:", int(df["ISIN"].eq("").sum()))

print("\nPER-SYMBOL ISIN COVERAGE")
for symbol, group in df.groupby("SYMBOL", sort=True):
    known = group[group["ISIN"].ne("")]
    unknown = int(group["ISIN"].eq("").sum())
    print(
        f"{symbol:12s} | known ISIN rows={len(known):4d} "
        f"| missing={unknown:4d} "
        f"| unique known ISINs={known['ISIN'].nunique()}"
    )

print("\nSYMBOLS WITH MULTIPLE KNOWN ISINS")
multi = []
for symbol, group in df.groupby("SYMBOL", sort=True):
    known = group[group["ISIN"].ne("")]
    if known["ISIN"].nunique() > 1:
        multi.append(symbol)
        print(f"\n{symbol}")
        summary = known.groupby("ISIN").agg(
            rows=("SOURCE_DATE", "size"),
            first_date=("SOURCE_DATE", "min"),
            last_date=("SOURCE_DATE", "max")
        ).reset_index()
        print(summary.to_string(index=False))

        print("Rows around ISIN transitions:")
        ordered = known.sort_values("SOURCE_DATE")
        changed = ordered["ISIN"].ne(ordered["ISIN"].shift())
        positions = list(ordered.index[changed])
        for idx in positions:
            loc = ordered.index.get_loc(idx)
            lo, hi = max(0, loc - 2), min(len(ordered), loc + 3)
            print(
                ordered.iloc[lo:hi][
                    ["SOURCE_DATE", "SYMBOL", "ISIN", "CLOSE", "PREVCLOSE"]
                ].to_string(index=False)
            )

print("\nISIN MISSINGNESS BY YEAR")
df["YEAR"] = df["SOURCE_DATE"].dt.year
print(
    df.groupby("YEAR").agg(
        rows=("SYMBOL", "size"),
        missing_isin=("ISIN", lambda s: int(s.eq("").sum())),
        symbols=("SYMBOL", "nunique")
    ).to_string()
)

print("\nAUDIT COMPLETE. Read-only; no files modified.")
