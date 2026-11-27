# NiftyVisionAI

NiftyVisionAI is a historical NIFTY 50 research project exploring data quality,
feature engineering, return prediction, and large-move event-risk ranking.

The project uses historical daily stock data and evaluates models using
chronological train, validation, and test splits.

> **Important:** The dataset currently covers January 2000 to April 2021.
> This is a historical research project, not a live-market forecasting system
> or a recommendation to buy or sell securities.

## Project Objectives

- Audit and clean historical NIFTY 50 data.
- Engineer time-series and market-behaviour features.
- Build leakage-aware chronological datasets.
- Establish simple statistical baselines.
- Compare regression and classification approaches.
- Investigate whether large five-day price moves can be ranked by risk.

## Dataset

- Source file: `data/raw/NIFTY50_all.csv`
- Historical coverage: 2000-01-03 to 2021-04-30
- Records: 235,192
- Symbols represented: 65

The processed feature dataset contains 235,192 rows and 19 columns.

Data quality checks included duplicate records, duplicate date-symbol
combinations, invalid dates, missing core fields, OHLC consistency, and
historical coverage gaps.

Some source fields have missing values, including Trades, Deliverable Volume,
and %Deliverble. Missing rolling-volatility values at the start of each
symbol's history are expected warm-up values and are not filled with zero.

## Feature Engineering

Features include:

- Daily and logarithmic returns
- 21-session rolling volatility
- Annualized volatility
- Close-to-open and intraday price ratios
- VWAP-to-close ratio
- Log volume and log turnover

The ML dataset uses a five-record forward return target:

`Target_Return_5D`

The target is aligned by symbol and future observation date. Rows whose target
windows cross chronological split boundaries are excluded.

## Chronological Evaluation

The dataset is split by trading date:

| Split | End date |
|---|---|
| Train | 2014-11-24 |
| Validation | 2018-02-07 |
| Test | 2021-04-30 |

The test set was reserved for final evaluation after model selection.

## Return Prediction Experiments

Several regression models were evaluated on the validation period.

| Model | Validation MAE |
|---|---:|
| Global train-median baseline | 0.030697 |
| Ridge regression, alpha 100 | 0.030885 |
| Random Forest | 0.030985 |
| HistGradientBoosting | 0.031024 |

The regression models did not outperform the global train-median baseline
on validation MAE.

These results suggest that the engineered features provide limited signal
for directly predicting five-day return magnitude in this experiment.

## Event-Risk Classification

The event-risk experiment defines an event as an absolute five-day return
at or above the 90th percentile of absolute returns in the training period.

The threshold was calculated from training data only:

**9.3035% absolute five-day return**

A logistic regression classifier was trained to rank the probability of
such events.

### Final Test Results

| Metric | Test result |
|---|---:|
| Average Precision | 0.1747 |
| Test event prevalence | 0.0650 |
| ROC-AUC | 0.7129 |
| Balanced accuracy | 0.6178 |
| Precision at 0.5 | 0.1920 |
| Recall at 0.5 | 0.3332 |
| F1 at 0.5 | 0.2437 |

### Risk Ranking

| Highest-risk group | Event rate | Lift |
|---|---:|---:|
| Top 5% | 25.40% | 3.91x |
| Top 10% | 20.23% | 3.11x |
| Top 20% | 15.19% | 2.33x |
| Top 30% | 12.84% | 1.97x |

The top 10% risk group captured 31.10% of test-period events.

This indicates historical ranking signal for large absolute moves. It does not
predict move direction and does not establish trading profitability.

## Important Limitations

- The historical dataset ends in April 2021.
- No current or live market data is included.
- Event-risk classification predicts large absolute moves, not direction.
- Historical ranking performance does not guarantee future performance.
- Transaction costs, slippage, portfolio construction, and live execution
  have not been evaluated.
- The results should not be interpreted as investment advice.

## Reproducibility

The project uses Python and scikit-learn. Dependencies are listed in
`requirements.txt`.

Model and evaluation scripts are located in `src/`.

## Current Research Conclusion

The tested regression models did not beat the simple train-median baseline
on validation.

The event-risk classifier showed stronger out-of-sample ranking performance
on the historical test period. The post-hoc year-by-year test diagnostic found
ROC-AUC above 0.65 in each test year and positive top-decile lift across all
years. This supports historical risk-ranking ability, but does not establish
current-market performance or trading profitability.

## Year-by-Year Test Robustness

The final test predictions were also examined by the year of `Target_Date`.
This is a post-hoc diagnostic of the completed test evaluation, not a model
selection or tuning step.

| Target year | Rows | Events | Event rate | Average Precision | ROC-AUC | Top 10% event rate | Top 10% lift |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2018 | 10,486 | 340 | 3.24% | 0.0559 | 0.6568 | 5.92% | 1.82x |
| 2019 | 12,005 | 488 | 4.06% | 0.0779 | 0.6604 | 9.42% | 2.32x |
| 2020 | 12,348 | 1,459 | 11.82% | 0.2649 | 0.7178 | 32.01% | 2.71x |
| 2021 | 3,920 | 234 | 5.97% | 0.1305 | 0.6869 | 17.35% | 2.91x |

The model's ROC-AUC was above 0.65 in each test year. The highest-risk
10% group had a higher event rate than the corresponding year's overall
event rate in every year, with lift ranging from 1.82x to 2.91x.

Event prevalence varied substantially across years, particularly in 2020.
Average Precision is sensitive to event prevalence and should be interpreted
alongside each year's event rate.

These results support historical risk-ranking ability across the observed
test years. They do not establish current-market performance or trading
profitability. The test set remains a completed final evaluation and must
not be used for further model tuning.
