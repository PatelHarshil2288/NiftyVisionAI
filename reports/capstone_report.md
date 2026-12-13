# NiftyVisionAI: NIFTY 50 Volatility and Portfolio Research

## Executive summary

This project analyzes historical Indian equity data to study volatility indicators, construct a transparent portfolio strategy, compare it with the NIFTY 50, and apply machine learning to future risk estimation. It addresses the four capstone tasks using a dataset that ends on 30 April 2021.

Across a held-out 2020-April 2021 sample, ATR relative to price and recent realized volatility were the strongest individual indicators of the next 21-session volatility. A Ridge model improved forecast error over a persistence baseline. Separately, a point-in-time top-ten portfolio selected by prior three-year Sharpe ratio outperformed the NIFTY 50 price-return series over the available 2014-2021 backtest, before and after modeled transaction costs. Neither result establishes what will perform best in the future.

## Dataset and preparation

The project uses the [Kaggle NIFTY-50 Stock Market Data](https://www.kaggle.com/datasets/rohanrao/nifty50-stock-market-data) stored locally as `data/raw/NIFTY50_all.csv`. The data contain 235,192 stock-date observations, 65 historical ticker symbols, and prices from 2000-01-03 through 2021-04-30.

Preparation includes sorting by symbol and date, validating unique date-symbol keys, checking OHLC consistency and missing fields, engineering daily returns, reviewing price discontinuities, and adjusting earlier prices for identified split and bonus events. Historical ticker aliases and index memberships are handled through separate references and audit registers. A number of ticker transitions and membership intervals retain qualification notes.

For this study, all return-derived results use price histories adjusted for splits and bonuses, not dividends. Volume is used as activity information; turnover was excluded because project audits found a large scale inconsistency in the cleaned field.

## Task 1: indicators associated with volatility

### Method

The direct volatility analysis covers 2011-01-01 to 2021-04-30. For each stock-date, it builds seven indicators from data available by that date: annualized trailing 21-session volatility, 14-session ATR divided by close, absolute overnight gap, intraday range divided by previous close, absolute daily return, log volume-spike ratio, and 63-session drawdown.

The target is the standard deviation of the next 21 observed daily returns, annualized by `sqrt(252)`. The chronological periods are training through 2017, validation in 2018-2019, and testing from 2020 through April 2021. A row is excluded when its future target crosses the end of its split. Ridge regression and histogram gradient boosting are selected by validation MAE; the selected Ridge model is refit on training and validation data and evaluated on the held-out test set. A trailing-volatility persistence model provides a baseline.

### Findings

| Model on test | Observations | MAE | RMSE | R² | Spearman correlation |
|---|---:|---:|---:|---:|---:|
| Ridge | 15,239 | 0.1113 | 0.1920 | 0.1924 | 0.5323 |
| Persistence baseline | 15,239 | 0.1490 | 0.2320 | -0.1799 | 0.4707 |

Ridge reduced MAE by approximately 25% against the persistence baseline. The 14-session ATR / close indicator ranked highest among individual signals (test Spearman correlation 0.519) and had a top-decile high-volatility-event lift of 2.79×. Trailing 21-session volatility (correlation 0.471; lift 2.62×) and intraday range (correlation 0.404; lift 2.28×) also ranked future risk. Volume spikes had a smaller association (correlation 0.132; lift 1.21×).

The event threshold was fixed at the training 90th percentile, an annualized future-volatility value of 0.4094. The share of observations above that unchanged threshold was 10.0% in training, 11.1% in validation, and 32.1% in test. This shift shows that the held-out test period, which includes the COVID-19 market shock, had a much higher volatility level than the earlier samples.

Permutation importance on the test set also ranked ATR / close first. Importance and correlations describe predictive association in this sample; they do not establish causality. See [Volatility Indicator Analysis](volatility_indicator_analysis.md) and the output CSVs in `data/processed/` for details.

## Task 2: candidate stocks and portfolio strategy

### Selection rule

For each annual formation, the strategy uses reconstructed NIFTY 50 membership active on the first portfolio session, measures each eligible stock's daily returns over the prior three years through year-end, requires at least 500 observations and recent history near formation, then selects the ten largest zero-risk-free-rate Sharpe ratios. The previous portfolio earns the first session's return; the new basket is bought at that session's close and receives equal target weights. Backtest costs are modeled at 0, 10, 25, and 50 basis points using one-way turnover.

The latest formation available is 2021, using history through 2020-12-31. The selected equal-weight candidates were:

| Rank | Stock | Prior three-year Sharpe | Prior three-year annualized volatility |
|---:|---|---:|---:|
| 1 | ASIANPAINT | 1.21 | 27.6% |
| 2 | NESTLEIND | 1.19 | 27.3% |
| 3 | INFY | 1.11 | 31.4% |
| 4 | BAJFINANCE | 1.06 | 45.4% |
| 5 | TCS | 1.04 | 28.5% |
| 6 | DRREDDY | 1.01 | 30.2% |
| 7 | HCLTECH | 0.98 | 31.0% |
| 8 | RELIANCE | 0.92 | 34.8% |
| 9 | HINDUNILVR | 0.87 | 25.7% |
| 10 | KOTAKBANK | 0.87 | 32.9% |

This is a historically selected basket as of the 2020 year-end formation date. It is not a current portfolio recommendation or a forecast of the highest future yield.

### Backtest result

The recorded backtest covers 1,809 aligned dates from 2014-01-02 to 2021-04-30. Although the price dataset spans about two decades, the validated point-in-time membership reference used in this strategy begins in 2014, so this portfolio test does not cover the full two decades.

| Series | Total return | CAGR | Annualized volatility | Sharpe, zero risk-free rate | Maximum drawdown |
|---|---:|---:|---:|---:|---:|
| Top-ten portfolio, net of 25 bps | 272.7% | 19.68% | 18.50% | 1.09 | -35.08% |
| NIFTY 50 price return | 135.2% | 12.39% | 17.41% | 0.77 | -38.44% |
| NIFTY 50 total return index | 157.0% | 13.76% | 17.41% | 0.84 | -38.27% |

The result is historical, and a high past Sharpe does not maximize future yield. As a single historical example, NESTLEIND ranked second at formation with a 1.19 prior Sharpe and 27.3% prior volatility; this is not a present-day recommendation. Stock data exclude dividend returns, so NIFTY 50 price return is the closer benchmark; comparing the portfolio with the dividend-inclusive TRI is not like-for-like. The backtest also depends on reconstructed index membership and historical ticker identities. Only 35 of the 50 active members had any lookback data in 2014, and missing holding returns are treated as zero. These assumptions can bias results. Canonical outputs and audit registers are in `data/processed/task2_point_in_time/`.

## Task 3: stock research dashboard

`dashboard/research_dashboard.py` is the interactive app. It provides:

- Canonical portfolio growth versus NIFTY 50 PR/TRI, risk metrics and model summaries.
- Stock selector and one-, three-, five-, or ten-year history windows.
- Adjusted-price growth compared with NIFTY 50 PR and TRI.
- Return, CAGR, annualized volatility, and maximum drawdown cards.
- Rolling 21-session volatility and held-out volatility forecast charts.
- Feature permutation-importance ranking and the latest historical candidate holdings.

Run `python scripts\run_submission_dashboard.py`, then open `http://127.0.0.1:8052`. The dashboard clearly labels its price-only stock series and historical end date. Stock/index comparisons begin on their first shared date.

## Task 4: feature engineering and machine learning

### Future volatility regression

The direct volatility model described under Task 1 uses price range, gaps, past returns, trailing volatility, trading volume, and drawdown features. It estimates a future risk measure; it does not predict return direction.

### Large-move event-risk classification

The existing compact logistic model defines an event as an absolute five-observation return at or above the 90th percentile observed in training. It is fitted with training plus validation data after the event threshold and feature set are fixed, then evaluated on the held-out test period. The final recorded evaluation reports 0.1919 Average Precision at a 0.0660 test event prevalence, 0.7330 ROC-AUC, and a 3.39× event rate in the highest-risk decile. Its class-balanced scores rank large-move risk; they are not calibrated probabilities and do not predict direction.

Feature engineering and chronological dataset construction are implemented in `src/feature_engineering_v2.py`, `src/build_ml_dataset_v2.py`, and `src/build_modeling_dataset_v2.py`. The event-risk test model is in `src/final_test_evaluation_niftyvision_env_v2.py`. The completed event-risk test period should not be used for additional model tuning.

## Reproduction

Install the pinned dependencies and run from the repository root:

```powershell
python src\data_cleaning.py
python src\adjust_prices_for_corporate_actions.py
python src\feature_engineering_v2.py
python src\build_ml_dataset_v2.py
python src\build_modeling_dataset_v2.py
python src\volatility_forecast_analysis.py
python src\final_test_evaluation_niftyvision_env_v2.py
python src\task2_point_in_time.py
python -m unittest discover -s tests -v
python scripts\run_submission_dashboard.py
```

The point-in-time portfolio script uses the validated local benchmark cache when present; without it, the script may request historical index data from NSE Indices.

## Limitations

1. The source data end on 2021-04-30 and cannot establish current market behavior.
2. The historical portfolio is an academic backtest, not a strategy proven to maximize future yield.
3. Stock histories are split/bonus adjusted but not dividend adjusted.
4. Several historical ticker and membership transitions retain qualification notes in audit registers.
5. Taxes, market impact, liquidity constraints, live execution, and changes in market structure are not modeled.
6. The volatility test period has substantially higher event prevalence than training and validation, so forecasts are sensitive to regime change.
7. None of the results or dashboard content is investment advice.
8. The turnover field is mis-scaled and unused; share volume is not split-adjusted, which may affect volume signals around corporate actions. Observed-row horizons can span data gaps.
