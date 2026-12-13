# NiftyVisionAI Capstone

NiftyVisionAI studies historical NIFTY 50 stocks to identify volatility signals, form a transparent portfolio strategy, compare it with the index, and demonstrate machine-learning approaches for risk estimation.

The capstone follows four tasks: (1) analyze indicators associated with volatility and large moves, (2) select candidate stocks and evaluate a portfolio strategy, (3) provide an interactive dashboard, and (4) engineer features and build machine-learning models.

> **Research scope:** The Kaggle source dataset covers 2000-01-03 through 2021-04-30. This repository is an educational historical analysis, not a live-market system or a recommendation to buy or sell securities.

## Professor's quick assessment

| Assignment question | Evidence and answer | Scope |
|---|---|---|
| 1. Explain stock volatility over the last decade | **Yes, for the decade available in the dataset.** Seven indicators are compared with subsequent realized volatility; ATR/price has the strongest held-out rank association. | The study covers 2011-April 2021, **not** the most recent decade ending in 2026. |
| 2. Choose promising stock for a portfolio | **Yes, as a historical candidate.** NESTLEIND is a documented 2021 example and a transparent rule selects a ten-stock historical basket. | A past risk-adjusted ranking does not establish current suitability or future returns. |
| 3. Build a stock-performance dashboard | **Yes.** The research dashboard compares the historical portfolio and index and explores individual stocks, indicators, and forecasts. | Historical observations end in April 2021. The accompanying PDF is a static snapshot; run the app to change selections. |
| 4. Engineer features and build ML solutions | **Yes.** A chronological 21-observation volatility regression and a five-observation large-move classifier are evaluated on held-out data. | Both estimate historical risk, not future price direction; the classifier scores are not calibrated probabilities. |

**Submission verdict:** This is a complete *historical research prototype* addressing all four tasks within the supplied data. If the assignment explicitly requires the most recent decade or a stock recommendation as of 2026, the answer is **no** until current data and validation are added. See the limitations and proposed next steps below.

## Run the submission dashboard

On Windows, from the project root, using Python 3.14.3:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements-lock.txt
.\.venv\Scripts\python scripts\run_submission_dashboard.py
```

Open **http://127.0.0.1:8052**. The first run builds missing cleaned, adjusted and feature datasets locally; later runs reuse them. Stop the server with Ctrl+C. The app uses saved historical results, not a live data feed. `requirements-lock.txt` records the resolved Windows/Python 3.14.3 environment; `requirements.txt` lists direct dependencies. Installing dependencies requires internet access; the dashboard and its included historical inputs do not require a live market feed. Other operating systems and Python versions have not been verified.

For a complete regeneration and submission checks, see [Reproducible workflow](#reproducible-workflow). The main dashboard is `dashboard/research_dashboard.py`. `dashboard_v2/app.py` is an alternative portfolio-only report; `dashboard/app.py` and the older notebooks and backups are historical experiments, not submission entry points.

## Dataset

- Source dataset: [NIFTY-50 Stock Market Data (2000-2021)](https://www.kaggle.com/datasets/rohanrao/nifty50-stock-market-data)
- Local source file: `data/raw/NIFTY50_all.csv`; the size-limited submission ZIP instead contains the identical file compressed as `data/raw/NIFTY50_all.csv.xz`. The cleaning script reads either format directly.
- Source observations: 235,192 rows across 65 historical ticker symbols
- Processed feature file: `data/processed/nifty50_features_v2.csv`
- Core data checks cover duplicate date-symbol keys, date validity, OHLC consistency, missing values, coverage gaps, and corporate-action price adjustments.

Raw ticker symbols include historical aliases and corporate identity changes. The portfolio workflow uses a separate historical membership reference and an explicit ticker mapping register. Some transitions remain qualified or provisional.

## Results at a glance

### 1. Volatility indicator analysis

The direct forward-volatility study uses observations from 2011-01-01 to 2021-04-30. It forecasts the next 21 observed-session realized volatility, annualized by `sqrt(252)`, using indicators known at the feature date. It splits chronologically: training through 2017, validation in 2018-2019, and test from 2020 through April 2021. Forward labels crossing split boundaries are excluded.

| Held-out test model | MAE | RMSE | R² | Spearman correlation |
|---|---:|---:|---:|---:|
| Ridge regression | 0.1113 | 0.1920 | 0.1924 | 0.5323 |
| Trailing 21-session volatility baseline | 0.1490 | 0.2320 | -0.1799 | 0.4707 |

ATR divided by close was the strongest single indicator in the test period: Spearman correlation with future volatility was 0.519, and its top decile had 2.79 times the test-period high-volatility event rate. Recent volatility and intraday range were also informative. These are historical predictive associations, not causal effects.

The test period was a different volatility regime: 32.1% of test labels exceeded the fixed training 90th-percentile volatility threshold, compared with 10.0% in training and 11.1% in validation. The period includes the 2020 market shock.

Details and methodology: [Volatility Indicator Analysis](reports/volatility_indicator_analysis.md). Reproducible entry point: `src/volatility_forecast_analysis.py`.

### 2. Candidate portfolio and backtest

`src/task2_point_in_time.py` selects the ten highest three-year Sharpe stocks among NIFTY 50 members active on the first portfolio session, using price history through the prior year-end. Equal target weights are applied at that session's close; the previous basket earns that first session's return. The backtest runs from 2014-01-02 through 2021-04-30, uses 25 basis points as its headline cost case, and reports sensitivity at 0, 10, and 50 basis points as well. The price dataset spans about two decades, but the validated point-in-time membership reference for this strategy begins in 2014, so this backtest covers 7.3 years rather than the full price-history period. Earlier membership releases exist in the official NSE archive, but extending the portfolio result requires constituent and adjusted-price coverage reconciliation first; see [Historical Backtest Extension Audit](reports/historical_backtest_extension_audit.md).

| Series | Total return | CAGR | Annualized volatility | Sharpe (zero risk-free rate) | Max drawdown |
|---|---:|---:|---:|---:|---:|
| Top-10 strategy, net 25 bps | 272.7% | 19.68% | 18.50% | 1.09 | -35.08% |
| NIFTY 50 price return | 135.2% | 12.39% | 17.41% | 0.77 | -38.44% |
| NIFTY 50 total return index | 157.0% | 13.76% | 17.41% | 0.84 | -38.27% |

These are historical backtest outputs, not expected future yields. The stock price series are split/bonus adjusted but do not include dividends, while the NIFTY TRI does. The price-return benchmark is the closer comparison available from these stock prices; the TRI comparison is informative but not like-for-like. Annual selections and the ticker verification register are in `data/processed/task2_point_in_time/`.

The latest formation in the available sample is 2021. It selected ASIANPAINT, NESTLEIND, INFY, BAJFINANCE, TCS, DRREDDY, HCLTECH, RELIANCE, HINDUNILVR, and KOTAKBANK from prior three-year risk-adjusted returns. This is a historical candidate list formed using data through 2020-12-31, not a current portfolio recommendation.

For a single historical example, NESTLEIND ranked second in that formation with a prior three-year Sharpe of 1.19 and annualized volatility of 27.3%. This uses formation-period information, not subsequent outcomes; it does not establish that the stock is suitable today.

### 3. Interactive dashboard

The dashboard opens with the canonical portfolio backtest, model summaries and headline evidence. A stock selector and window allow exploration of adjusted-price growth, volatility, drawdown and held-out forecasts; it also displays indicator importance and historical holdings. Stock/index charts start on their first common date; benchmark coverage begins in 2014.

### 4. Machine-learning solutions

The project contains two complementary ML problems:

- **Future realized-volatility regression:** Ridge and histogram gradient boosting are compared on validation MAE. Ridge is refit on train plus validation and evaluated on the held-out test interval. On test, it beats the persistence baseline for MAE, RMSE, R², and rank correlation.
- **Large-move event-risk classification:** A class-balanced logistic model ranks observations by risk of an absolute five-observation return exceeding a threshold fixed from training data. The final recorded test evaluation reports Average Precision 0.1919 against 0.0660 event prevalence and ROC-AUC 0.7330. The top-risk decile has 3.39× the overall test event rate. Its scores are not calibrated probabilities; it does not predict direction.

Feature and target construction is in `src/feature_engineering_v2.py`, `src/build_ml_dataset_v2.py`, and `src/build_modeling_dataset_v2.py`. Event-risk modeling is in `src/final_test_evaluation_niftyvision_env_v2.py`. The final test period is a completed evaluation and should not be used to tune the classifier.

## Reproducible workflow

The submission's authoritative portfolio results and diagnostics are in `data/processed/task2_point_in_time/`; the saved volatility and event-risk results are the explicitly named `volatility_forecast_*`, `volatility_indicator_*` and `final_test_*_niftyvision_env_v2.csv` files in `data/processed/`. Older `task2_final`, `task2_final_corrected`, legacy dashboard CSVs and notebooks are not interchangeable with these results. The only required file in `task2_final/` is the local benchmark cache.

After installing dependencies, run the following from the repository root to regenerate everything. **These commands overwrite the named generated outputs**, including the frozen submission results:

```powershell
.\.venv\Scripts\python src\data_cleaning.py
.\.venv\Scripts\python src\adjust_prices_for_corporate_actions.py
.\.venv\Scripts\python src\feature_engineering_v2.py
.\.venv\Scripts\python src\build_ml_dataset_v2.py
.\.venv\Scripts\python src\build_modeling_dataset_v2.py
.\.venv\Scripts\python src\volatility_forecast_analysis.py
.\.venv\Scripts\python src\final_test_evaluation_niftyvision_env_v2.py
.\.venv\Scripts\python src\task2_point_in_time.py
.\.venv\Scripts\python -m unittest discover -s tests -v
.\.venv\Scripts\python scripts\run_submission_dashboard.py
```

The portfolio script uses the included local benchmark cache when present. If the cache is absent, it may request historical index data from an undocumented NSE Indices endpoint. Model scripts refit their estimators and save metrics and predictions, not serialized models. Stock and modeling datasets are generated locally and excluded from Git because of their size. Historical exploratory notebooks may require additional Jupyter/Excel dependencies and contain machine-specific paths; they are not required to run the submission.

## Submission package and evidence map

The size-limited ZIP is a **curated, runnable submission**, not a snapshot of every experiment in the working repository. Extract the entire ZIP before running commands; do not run the scripts from inside the archive.

| Location | Purpose |
|---|---|
| `NiftyVisionAI_Dashboard.pdf` | Static printout of the rendered dashboard, also supplied separately. |
| `dashboard/research_dashboard.py` and `dashboard/assets/research_dashboard.css` | Authoritative dashboard and styling. |
| `scripts/run_submission_dashboard.py` | Checks the included inputs, prepares missing price features, and starts the app. |
| `data/raw/NIFTY50_all.csv.xz` | Losslessly compressed source data; read directly by the cleaning script. |
| `data/processed/task2_point_in_time/` | Canonical portfolio results, holdings, benchmark and audit registers. |
| `data/processed/volatility_*` and `final_test_*` | Saved volatility predictions, indicator evidence and model metrics. Event-risk predictions can be regenerated. |
| `data/processed/corporate_action_events.csv`, `data/processed/task2_final/nifty50_benchmark_data.csv`, `data/reference/` | Inputs used to rebuild adjusted prices and the historical portfolio. |
| `src/` and `tests/` | Canonical preparation, feature engineering, model, portfolio and regression-test scripts. |
| `reports/capstone_report.md` and `reports/volatility_indicator_analysis.md` | Detailed research narrative, methods and interpretation. |

Older experiments, notebooks, intermediate generated datasets, environments and unrelated backup files are intentionally excluded from the ZIP. Large intermediate CSVs are recreated locally by the documented commands. The PDF reflects the default dashboard view, not every possible stock selection.

## Recommended next steps

1. For a **current-decade** study, acquire and verify recent prices, corporate actions and historical index membership, then rerun the analysis with a new untouched test period.
2. Resolve constituent coverage and ticker transitions; test how alternative treatments of missing holding returns change the backtest.
3. Use comparable dividend-adjusted stock and benchmark returns, and test realistic execution costs, liquidity and taxes.
4. Evaluate model stability across additional market regimes and quantify uncertainty before considering any real-world use.

## Important limitations

- The latest observation is 2021-04-30; no live or recent market data is included.
- Historical portfolio selection does not establish the maximum future yield.
- Stock prices are adjusted for splits and bonuses, but not dividends. Corporate actions and ticker transitions can affect price continuity.
- The reconstructed point-in-time membership reference and several ticker mappings retain source or effective-date qualifications; see the audit register.
- Although each formation starts with 50 members, only 35 had available lookback prices in 2014; missing constituent histories can bias selection and the backtest. The 14 recovered securities are not included in the adjusted price base.
- The cleaned turnover field is mis-scaled and is not used by these models or the portfolio. Raw share volume is not adjusted for splits, so volume-spike features near corporate actions require caution.
- The portfolio is selected by historical risk-adjusted performance, not by a guarantee of future performance. Rebalance timing and transaction costs are modeled assumptions.
- Price gaps and missing observations are material: the backtest treats missing holding returns as zero; ML horizons count observed rows, not necessarily consecutive exchange sessions.
- The event-risk classifier detects large absolute moves and does not predict direction. Volatility regression estimates a risk measure, not return.
- The 2020-2021 test regime differs materially from training and validation.
- Results exclude live execution effects, taxes, liquidity constraints, and market impact.
- Nothing in the dashboard or reports is investment advice.
