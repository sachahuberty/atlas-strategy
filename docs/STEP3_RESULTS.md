# Step 3 results

Rules fixed beforehand in `docs/STEP3_PROTOCOL.md`; finalists and the
recommendation frozen in `docs/STEP3_FINALISTS.md` before the test. All
numbers are net of 10 bp costs and use one scoring function
(`research/step3/compare_all.py`).

## Outcome

**The goal of better 2022-2026 results is not met.** None of the six
finalists beats the current Atlas on that period, by return or by Sharpe.
The mix recommended before the test reaches a Sharpe of 0.38, against
0.57 for the current Atlas and 0.51 for SPY. The best test result is still
that of step 2: the current Atlas with the trend filter (0.65, worst drop
-7.7%).

| 2022-01 to 2026-10-22 | Return | Volatility | Sharpe | Worst drop | Sharpe, costs x3 and one day late |
|---|---|---|---|---|---|
| **1. Mix of E, R, M, H (recommended before the test)** | 7.6% | 10.2% | 0.38 | -14.9% | 0.31 |
| 2. Growth: E alone | 7.9% | 14.1% | 0.33 | -21.7% | 0.24 |
| 3. E with the S&P 500 only | 7.3% | 11.9% | 0.31 | -19.5% | 0.20 |
| 4. Mix without machine learning | 7.2% | 10.4% | 0.34 | -15.4% | 0.26 |
| 5. Atlas optimiser with new views | 9.7% | 11.7% | 0.51 | -15.4% | 0.46 |
| 6. Growth mix, half E | 7.8% | 11.2% | 0.37 | -15.7% | 0.29 |
| Current Atlas | 9.8% | 10.5% | 0.57 | -15.9% | |
| Current Atlas + trend filter (step 2) | 9.0% | 7.6% | 0.65 | -7.7% | |
| Permanent portfolio (repo version) | 9.4% | 8.7% | 0.62 | -13.4% | |
| SPY | 11.9% | 17.3% | 0.51 | -24.5% | |

| Return by year | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|
| 1. Mix (recommended) | -12.1% | 16.9% | 14.7% | 15.5% | 4.3% |
| 2. Growth | -20.9% | 25.2% | 23.3% | 8.7% | 8.5% |
| 5. Atlas optimiser, new views | -13.4% | 14.0% | 16.9% | 24.0% | 8.9% |
| Current Atlas | -7.8% | 11.5% | 11.5% | 21.3% | 12.7% |
| SPY | -18.2% | 26.2% | 24.9% | 17.7% | 12.9% |

![Value of 100 invested](step3_test.png)

## Over a longer period the order reverses

| Sharpe | 2014-2021 (used to choose) | 2022-2026 (test) | 2014-2026 | Worst drop 2014-2026 |
|---|---|---|---|---|
| 1. Mix (recommended) | 0.99 | 0.38 | 0.74 | -15.0% |
| 5. Atlas optimiser, new views | 0.86 | 0.51 | 0.72 | -19.9% |
| Current Atlas | 0.49 | 0.57 | 0.52 | -23.2% |
| SPY | 0.85 | 0.51 | 0.72 | -33.7% |

The 2014-2026 column must not be read as a win: eight of its twelve years
were used to choose the new strategies.

The test gap is not statistically clear either. In a paired block
bootstrap, the recommended mix has the better Sharpe than the current
Atlas in 25% of the 2022-2026 samples, and a better Sharpe than SPY in
36%. Finalist 5 and the current Atlas are close to a coin flip (42%).

## Why the current Atlas did well in the test

Post-hoc explanation (`why.py`, `why2.py`); nothing was chosen from it.

- It behaves like a fixed portfolio: its daily returns have a 0.98
  correlation with the static Permanent portfolio on 2022-2026 (0.96 on
  2014-2021), and the Permanent portfolio scores slightly better on the
  test. Its signals, held back by the 2% weekly turnover cap, add little.
- It holds about 24% in gold, silver, oil and broad commodities at all
  times. They returned 14% to 26% a year in 2022-2026 and supplied about
  5 of its 10 points of yearly return. The same holdings returned
  between -19% (oil) and +5% (gold) a year in 2014-2021, where the current Atlas made 5.2% a year
  against 14.7% for SPY.

## Why the new strategies did worse

- In 2022 the trend rules sold late and bought back late. The growth
  version lost about 13% from January to April, still largely invested,
  then sat out the rebounds of July, October and November (SPY +9%, +8%
  and +6%). It ended the year at -20.9%, below SPY. Defensive assets did
  not make up for it, because bonds fell too.
- In 2025 it missed the May rebound (SPY +6.3%, growth version -1.8%) and
  ended the year at 8.7%, against 17.7% for SPY.
- Machine learning helped a little inside the mix (0.38 against 0.34
  without it).

## How much was tried

About 61,400 variants in step 3, plus 187 in earlier steps. Probability
that the best variant of a family is luck (CSCV): momentum 34%, risk
parity 54%, minimum variance 58%, regimes 34%, machine learning 14%, mean
reversion 24%.

## The current Atlas with 180 other settings

Asset cap (20%, 35%, 50%), weekly turnover cap (2% to none), trend filter,
market proxy and risk aversion, on 2014-2021. The best setting reaches a
Sharpe of 0.68 and the median 0.51, against 0.85 for SPY. None meets the
rule of addendum 3, so none was run on 2022-2026.

The grid also says what the step 2 trend filter is worth. In 90 pairs
with and without it, the worst drop is smaller in all 90, but the Sharpe
is higher in only a third. With the settings Atlas uses today it helps
(0.56 against 0.49). It is reliable protection, not a source of return.

## From the course and the book

Kept: the autoencoder anomaly score (session 8), the variance-clock
moving average and momentum (session 7), risk parity and the optimiser
(sessions 4 and 5), overlapping holding periods (Chan, ch. 6). Tested and dropped: hidden
Markov and K-Means regimes, z-score dips, pairs of ETFs, CPPI, volatility
targets.

## Notes on the test itself

- The finalists were run, then a small flaw was fixed and they were run
  again: the scale of the machine-learning forecasts was computed on the
  full period, which slightly looked ahead. The largest
  change in any Sharpe, return or drop was 0.0012. Weights up to 2021 are now identical to the selection run.
- The individual sleeves and the explanations above were looked at after
  the test. 2022-2026 is now used up: any further tuning on it would only
  fit the past.

## Status

The recommended mix is in `src/atlas/sleeves.py` and `sleeve_models.py`,
**off** in `config/config.yaml`, and reproduces the research weights. It
needs LightGBM, which is not in the requirements files yet. The
live strategy is unchanged. The test does not support replacing it with
the mix. The trend filter of step 2 is the only change with better numbers
both before and during the test, and it is also off. The
only clean way left to compare the two is to record the new mix each week
next to the live one, without acting on it.
