# Historical Backtest Extension Audit

## Purpose

The capstone describes two decades of NIFTY 50 history. The current stock-selection backtest covers 2 January 2014 through 30 April 2021 because the project's validated point-in-time membership file starts in 2014. This audit checks whether a longer backtest can be added without introducing unsupported membership or price assumptions.

## Findings

- The adjusted stock-price file spans 3 January 2000 through 30 April 2021 and contains 65 ticker symbols overall.
- Distinct ticker coverage by calendar year is incomplete in the earlier period: 34 symbols in 2000, 35 in 2002, 41 in 2004, 44 in 2005, 47 in 2008–2009, and roughly 49–51 in 2010–2021. A symbol count near 50 does not prove that the correct NIFTY 50 companies are present.
- `data/reference/nse_index_membership_history_corrected.csv` starts at 1 January 2014. Its 2014 opening rows are marked `snapshot_floor`; that is an explicit reconstruction boundary, not proof of the full earlier history.
- The official [NSE Indices media archive](https://www.niftyindices.com/media) lists index-change notices dating back to at least 2002. These notices provide a primary-source path for reconstructing older additions and removals, subject to extracting and checking each relevant NIFTY 50 change and effective date.
- I assessed a public [community reconstruction of NSE index history](https://github.com/BKKB20/nse-index-history) as a possible cross-check. Its own README reports three unprocessed scanned circulars and incomplete company-to-ticker mapping before 2010. It is not an authoritative input and does not resolve the project's price coverage gap, so it has not been added to the project data or used in results.
- Existing ticker-transition and recovered-constituent audits identify unresolved mappings and securities that are not integrated into the adjusted-price base. The raw ticker count therefore cannot be treated as a complete historical index universe.

## Decision

Do not extend the reported point-in-time strategy backtest yet. First reconstruct membership from dated official notices, audit every company-name-to-ticker mapping, and verify that each included constituent has an adjusted price series over its eligible dates. Community data can be used as a lead for finding notices, but must be checked against the official releases. If price coverage is missing, keep the full historical market analysis separate from the narrower, defensible portfolio backtest and report both windows clearly.

## Reproducible local checks

```powershell
python -c "import pandas as pd; d=pd.read_csv('data/processed/nifty50_adjusted_prices.csv',usecols=['Date','Symbol']); d['Date']=pd.to_datetime(d.Date); print(d.groupby(d.Date.dt.year).Symbol.nunique())"
```

The existing point-in-time portfolio script and membership inputs are `src/task2_point_in_time.py` and `data/reference/nse_index_membership_history_corrected.csv`. The current strategy results remain in `data/processed/task2_point_in_time/`.

## Source

- [NSE Indices media archive](https://www.niftyindices.com/media) — official historical press releases and index-change notices.
