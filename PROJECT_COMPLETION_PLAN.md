# NiftyVisionAI Project Completion Plan

**Status:** The four tasks have historical research implementations. The submission uses the point-in-time portfolio results and the research dashboard; historical extension and live-market use remain outside the validated scope.

This checklist distinguishes the professor's requirements from the existing project work and additions made for this capstone.

## Assignment mapping

| Task | Professor's requirement | Existing work and additions | Remaining review |
|---|---|---|---|
| 1 | Analyze dataset indicators that best explain stock volatility and unpredictability in the last decade. | Existing rolling volatility, ATR, overnight gap, intraday range, volume-spike, drawdown, and event-risk analyses. Added a direct next-21-session volatility forecast with chronological holdout, split-boundary exclusions, indicator associations, and permutation importance. Results are in `reports/volatility_indicator_analysis.md`. | Keep interpretation predictive rather than causal; consider whether the report needs figures in addition to its tables. |
| 2 | Choose promising stocks for a portfolio based on the analysis. | Existing annual top-ten three-year Sharpe strategy uses reconstructed point-in-time NIFTY 50 membership. README and capstone report now show the selection rule, latest historical basket, cost case, PR/TRI comparisons, and key adjustment caveats. | Clarify historical candidate status and membership/ticker uncertainties. Add other selection rules only if multiple strategy comparisons are expected by the evaluator. |
| 3 | Build a dashboard to analyze stock performance. | `dashboard/research_dashboard.py` presents the canonical portfolio, stock performance, volatility forecasts, event-risk model and candidate basket. `scripts/run_submission_dashboard.py` prepares missing price data on first run. | Use the research dashboard at `http://127.0.0.1:8052/` as the submission entry point. |
| 4 | Feature engineer and build machine-learning solutions for the business. | Existing chronological event-risk classification plus new direct volatility regression with Ridge and histogram gradient boosting. README and report document results and model limitations. | Preserve the completed event-risk test holdout and ensure output tables remain synchronized with docs. |

## Cross-project review items

1. Keep the final report, dashboard, README and results aligned with `data/processed/task2_point_in_time/` and the named model outputs described in the README.
2. Preserve the caveat that the stock prices omit dividends while the TRI includes them.
3. Keep historical ticker transitions and point-in-time constituent evidence qualified where audit registers do not establish official effective dates. The official NSE archive reaches at least 2002, but the local validated membership file begins in 2014; see `reports/historical_backtest_extension_audit.md` before extending results.
4. Turnover in the cleaned dataset is mis-scaled in existing audits; it is not used by the new volatility model or the top-ten strategy, but must be corrected before any turnover-based signal is added.
5. Recovered historical constituents remain outside the original adjusted price base and should not be silently included in downstream analysis.
6. All results stop at 2021-04-30 and cannot support claims about current market conditions or guaranteed future returns.
7. Do not claim a full two-decade constituent backtest until historical membership and missing adjusted-price coverage have both been reconciled.
8. Use the README's clean-machine setup and focused `unittest` checks; exploratory notebooks and the old dashboard are not submission entry points.

## Files added or updated

- `src/volatility_forecast_analysis.py`
- `data/processed/volatility_forecast_*.csv` and `data/processed/volatility_indicator_*.csv`
- `dashboard/research_dashboard.py`
- `dashboard/assets/research_dashboard.css`
- `reports/volatility_indicator_analysis.md`
- `reports/capstone_report.md`
- `README.md`
