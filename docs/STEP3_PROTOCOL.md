# Step 3 protocol: wide strategy search

**Committed before any strategy in this search was run.**

## Goal

Sacha asked (2027-01-01) for a wide search over new techniques, machine
learning and parameters, with better results on the 2022-2026 test
period than the current strategy.

## Why the search never looks at 2022-2026

With hundreds of variants, some will look excellent on 2022-2026 by luck
alone, and picking those would say nothing about the future. So every
variant is designed, tuned and chosen on data through 2021-12-31. Only a
short list is then run on 2022-2026, and every result on that list is
reported, good or bad.

## Data

- The same 22 ETFs, with prices back to 2006, so the selection period
  now contains the 2008 crisis. Selection window: **2008-01-01 to
  2021-12-31** (14 years). Machine learning needs training data first, so
  its selection window is 2010-2021, and it is compared with the others
  on those same years.
- Cash rate: 3-month T-bill (DTB3) from 2010, BIL's own return before.
- Known bias: the ETF list was screened with data through 2021.
- Known contamination: earlier work showed that trend rules and
  commodities did well in 2022. Ideas below are published ones, but the
  choice of ideas cannot be fully blind to that.

## Accounting

Weekly decision at the last close of the week, same execution and cost
convention as `backtest.run`, 10 bp on one-way turnover, long-only, no
leverage. The 2% weekly turnover cap and the 20% per-asset cap are
treated as parameters. Finalists are also stress-tested with triple costs
and with one extra day of execution delay.

## Families searched

1. Momentum rotation with absolute-momentum and canary filters (dual
   momentum, HAA, BAA and DAA style rules).
2. Trend-filtered risk parity and inverse volatility, with a volatility
   target.
3. Momentum plus minimum variance (adaptive asset allocation).
4. Regime models on the stock market (hidden Markov, trend, volatility).
5. Machine learning on a weekly panel: ridge, random forest, gradient
   boosting, neural network. Yearly walk-forward refits with a purge gap.
6. Ensembles of the above.

## Choosing finalists

- **Robustness first:** a configuration is scored by the lower of its
  excess Sharpe on the two halves 2008-2014 and 2015-2021 (2010-2015 and
  2016-2021 when machine learning is involved).
- Within a family, an average of many parameter settings is preferred to
  the single best setting.
- A finalist must beat SPY's Sharpe over the whole selection window.
- At most 6 finalists go to the 2022-2026 test, chosen and committed
  before it is run.
- The recommended strategy is named **before** the test, on selection
  data only. If another finalist does better on the test, that is
  reported but does not change the recommendation by itself.
- The number of variants tried and the probability of backtest
  overfitting (CSCV) are reported.
