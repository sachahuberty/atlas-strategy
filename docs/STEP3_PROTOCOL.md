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

## Addendum 1 (2027-01-01, after the momentum grid, before every other run)

Sacha also asked to use Ernie Chan's *Algorithmic Trading* (Wiley, 2013).
Ideas taken from it, all tuned on data through 2021 like the rest:

- Time-series momentum with separate look-back and holding periods
  (ex. 6.1), held in overlapping tranches, and the same combined with a
  short-term mean-reversion entry (ch. 6).
- Cross-sectional mean reversion between ETFs, only for ETFs in an
  uptrend (ch. 4, "imposing a momentum filter on mean-reversal
  strategies").
- CPPI-style drawdown control: exposure shrinks as the drawdown
  approaches a limit (ch. 8).
- Leading risk indicators: high yield credit and equity volatility
  (ch. 8).
- Kelly reasoning for allocation under a leverage limit (ex. 8.2).

Not testable with our data: futures roll returns (ch. 5 and 6), short
legs, intraday strategies and news or order-flow signals.

**Extra robustness check, the bond tailwind.** The momentum grid's best
scores on 2008-2021 are bond-heavy mixes. Yields fell for most of that
window, so bond ETFs earned far more than the 0.5% to 2.5% that yields
offered at the end of 2021. That part could not repeat, and this was
known at the end of 2021. So every variant is run twice: on actual data,
and on data where each bond ETF's average excess return is lowered to
what end-2021 yields offered (`lib.remove_bond_tailwind`). The selection
score becomes the **lowest of the four excess Sharpe ratios** (two halves,
with and without the tailwind). We also know today that bonds fell in
2022, so this rule is not blind, but it uses only end-2021 information.

Two profiles are looked for: **balanced** (best score) and **growth**
(highest return among variants with a drawdown no worse than about -30%
and a Sharpe above SPY's).

## Addendum 2 (2027-01-01, before the ensembles)

- Sacha's IE course is a second source of ideas: HMM and K-Means regimes,
  autoencoder anomaly score, "time dilation" moving average (session 7),
  z-score dips (session 10), HRP and risk parity (session 4).
- **Extra data for stock-market regime signals: 2001-2007.** The S&P 500
  and Nasdaq daily indices for 1999-2018 that ship with the `arch`
  package cover the slow 2000-2002 bear market, which our ETFs do not.
  Result: the anomaly and volatility signals, the best on 2008-2021, fail
  there (Nasdaq drawdown -62%), while trend signals hold (-9% to -23%).
  They are fast-crash detectors only, so they are used multiplied by a
  trend signal, never alone: `risk = trend x calm`.
- Picking the best variant of a family does not work: in the risk family
  the best variant in one half of the blocks ends up at the median in the
  other half (probability of overfitting 54%). So the finalists are
  averages over settings, not single best variants.

## Addendum 3 (2027-01-01, after the six finalists were tested, before any result of family 8)

Family 8 (the current Atlas engine with 180 other settings) was started
before the test but was still running when the six finalists were frozen.
Rule for it, written before reading any of its results:

- Same data (2014-2021) and same score (lower excess Sharpe of the two
  halves). The pick is the setting with the best score.
- It goes to the 2022-2026 test only if it meets the finalist rule above:
  a higher excess Sharpe than SPY on the whole selection window (0.849).
- If tested, it is a seventh look, beyond the limit of six, and is
  reported as such.
- No other new variant is run on 2022-2026. In particular, adding
  commodities because they did well in the test is excluded.
