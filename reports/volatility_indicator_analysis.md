# Volatility Indicator Analysis

## Research question

Which observable indicators help estimate stock-level realized volatility over the next month of trading sessions?

## Data and method

- Source: the project's corporate-action-adjusted NIFTY 50 constituent price history, represented by `data/processed/nifty50_features_v2.csv`.
- Study window: 2011-01-01 through 2021-04-30, the latest decade available in this dataset.
- Forecast target: standard deviation of the next 21 observed daily returns, annualized by `sqrt(252)`.
- Inputs measured at the feature date: trailing 21-session volatility, 14-session ATR as a share of close, absolute overnight gap, intraday range, absolute daily return, log volume-spike ratio, and 63-session drawdown.
- Chronological split: training through 2017, validation in 2018-2019, and held-out test in 2020 through April 2021. Rows whose 21-session target crosses a split boundary are excluded.
- The Ridge and histogram gradient boosting models were compared on validation MAE. Ridge was selected, refit on training plus validation, and evaluated once on the test period. The persistence baseline carries forward trailing 21-session volatility.
- Indicator importance is assessed by shuffling one held-out test feature at a time and measuring the resulting increase in MAE. This is predictive association, not causal attribution.

## Results

The validation set contained 23,030 rows. Ridge achieved MAE 0.0696 in annualized-volatility units, slightly lower than histogram gradient boosting (0.0696; Ridge was lower before rounding) and materially lower than the persistence baseline (0.0874).

| Held-out test model | Rows | MAE | RMSE | R² | Spearman correlation |
|---|---:|---:|---:|---:|---:|
| Ridge | 15,239 | 0.1113 | 0.1920 | 0.1924 | 0.5323 |
| Persistence: trailing 21-session volatility | 15,239 | 0.1490 | 0.2320 | -0.1799 | 0.4707 |

Ridge reduced test MAE by about 25% against the persistence baseline. The negative baseline R² indicates that carrying forward recent volatility was worse than predicting the test-set mean under that metric during this unusually turbulent test period.

### Indicator associations on the held-out test period

The event threshold is the 90th percentile of the training target (annualized future volatility 0.4094). The test period's rate above that fixed threshold was 32.1%, versus 10.0% in training and 11.1% in validation, showing a substantial volatility-regime shift.

| Indicator | Spearman correlation with future volatility | High-volatility rate in its top decile | Lift vs test rate |
|---|---:|---:|---:|
| ATR / close (14 sessions) | 0.519 | 89.7% | 2.79× |
| Trailing annualized volatility (21 sessions) | 0.471 | 84.3% | 2.62× |
| Intraday range / previous close | 0.404 | 73.4% | 2.28× |
| Absolute overnight gap | 0.262 | 70.0% | 2.18× |
| Absolute daily return | 0.234 | 62.7% | 1.95× |
| Log volume-spike ratio | 0.132 | 38.7% | 1.21× |
| 63-session drawdown | -0.366 | 19.8% | 0.62× |

ATR / close had the strongest rank association and was by far the largest permutation-importance feature for Ridge (test MAE increased by 0.0217 when shuffled). Drawdown's negative association indicates that deeper drawdowns tended to coincide with higher subsequent volatility in this test sample. These relationships do not establish that an indicator causes volatility.

## Interpretation and limits

The results support using range-based measures, particularly ATR / close, together with recent volatility when ranking near-term risk in this historical sample. They do not identify market direction or guarantee future returns. The test interval includes the 2020 market shock and its unusually high event prevalence, so the model should be treated as a historical demonstration, not a live-market risk engine.

Prices are split/bonus adjusted, not dividend adjusted. Share volumes are not split-adjusted, so volume-spike signals around corporate actions require caution. Horizons count observed rows and can span data gaps. Correlated indicators also mean individual permutation importance should not be read as an independent causal contribution. The source data end on 2021-04-30 and represent historical NIFTY 50 constituents rather than current securities. See the generated validation, test, association, importance, and prediction CSV files in `data/processed/` for row-level results.

## Reproduce

From the repository root:

```bash
python src\feature_engineering_v2.py
python src\volatility_forecast_analysis.py
```

The second command writes the metrics, split event rates, test associations, permutation importance, and held-out test predictions under `data/processed/`.
