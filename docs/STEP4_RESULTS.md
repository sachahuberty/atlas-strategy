# Step 4 results: the big search

Rules, written before the first run: [STEP4_PROTOCOL.md](STEP4_PROTOCOL.md).
Code: `research/step4/`. Every tested strategy:
[strategies_tested.csv](../reports/step4/strategies_tested.csv).

## In short

- **1,014,493 combinations** were trained on US ETFs, 2008-2021, plus 316
  daily strategies from Chan's book, two neural-network and meta-learning
  designs and ten published strategies.
- **74** strategies went to the loop test (US 1973-2006). **40** passed.
- **10** were frozen and sent to the last test (Europe, Japan, China, US
  2022-2026), opened once. **3 passed.**
- None of the 3 beats the S&P 500 in the US since 2022. All 3 return less
  than the index in Europe and Japan: they win on risk, not on return.
- On average over the four markets they do as well as the current Atlas
  with its trend filter, not better.
- Nothing was installed in the live version.

## The three that passed everything

Sharpe ratio over cash; index in brackets.

| | US 1973-2006 | Europe 2014-26 | Japan 2014-26 | China 2018-26 | US 2022-26 |
|---|---|---|---|---|---|
| **Mix of 4 published strategies** | 0.75 (0.36) | 0.61 (0.55) | 0.93 (0.66) | 0.64 (0.04) | 0.26 (0.43) |
| **Nothing chosen: crowd + ML + published + online** | 0.84 (0.50) | 0.72 (0.55) | 0.85 (0.66) | 0.52 (0.04) | 0.25 (0.43) |
| **Committee of 40, with short positions** | 0.86 (0.36) | 0.75 (0.55) | 0.87 (0.66) | 0.44 (0.04) | 0.28 (0.43) |
| Fixed mix | 0.43 | 0.69 | 0.63 | 0.41 | 0.25 |

Yearly return / worst drop:

| | US 1973-2006 | Europe | Japan | China | US 2022-26 |
|---|---|---|---|---|---|
| Mix of 4 published | 11.5% / -17% | 4.4% / -16% | 6.3% / -11% | 8.4% / -12% | 6.0% / -11% |
| Nothing chosen | 11.6% / -17% | 5.1% / -16% | 6.0% / -14% | 6.6% / -11% | 5.7% / -10% |
| Committee, short | 11.2% / -9% | 4.7% / -12% | 5.5% / -11% | 5.3% / -8% | 5.6% / -7% |
| Index | 11.0% / -47% | 8.5% / -36% | 11.7% / -33% | 1.7% / -42% | 10.5% / -24% |

Strategies with machine learning start in 1975 in the older test, when the
index did 0.50 (13.4% a year).

1. **Mix of 4 published strategies** (`classics.mixed`): a quarter each in
   Faber's trend rule (an asset is held only above its 200-day average),
   Adaptive Asset Allocation (best half by six-month momentum, minimum
   variance), Protective Asset Allocation (top six; the more assets fall,
   the more Treasuries) and risk parity with a trend filter. Monthly, no
   tuned setting. Long only.
2. **Nothing chosen**: a quarter each in 1,000 random strategies rotating
   among stock groups, 1,000 random strategies driven by machine-learning
   forecasts, two published rules, and online learning that gives more
   weight to recent winners. Long only.
3. **Committee of 40 with short positions**: average of the 40 most stable
   short-selling strategies of the guided search. Needs a margin account.

## Is it luck?

- **Over the three markets never used before**, the average Sharpe gain
  over the index is +0.26 to +0.32, with a 4 to 6% chance of seeing that
  without any real edge. Over the fixed mix it is +0.11 to +0.16 (8 to
  20%): not proven.
- **Random strategies pass the last test too**: 22% of single ones, 50% of
  averages of 40, and all 3 averages of 1,000 (14%, 12% and none with short
  positions and borrowing). Three out of ten is therefore
  no proof of a good choice. What works is the recipe (several asset
  classes, trend, market regimes, averaged widely), not the settings.
- The three survivors and the other finalists move together (weekly
  correlation 0.84 to 0.99 in the US): about one idea, not ten.

## Overfitting and underfitting

- **The best of the first 320,000 strategies** (150,000 random, then a
  guided search): Sharpe 1.33 in training, **-0.04** in the loop test.
- **Probability of backtest overfitting** when keeping the single best
  strategy: **74%**. Its Sharpe goes from 1.44 when chosen to 0.58 after.
- **Nested validation over 48 years** (choose on seven periods, judge on
  the eighth): best single strategy 0.35 to 0.69, best 300 0.71 to 0.73,
  600 drawn **at random 0.77**, S&P 500 0.57, fixed mix 0.61. No way of
  choosing or weighing (additive model, shrunk mean-variance, greedy
  ensembles) reliably beat the plain average.
- **Machine learning.** Forecasts correlate 0.33 to 0.49 with the past
  they were fitted on and 0.10 to 0.14 with the following year; bigger
  models fit the past better and the future worse. The network that picks
  weights directly: Sharpe 2.5 to 3.0 on its past, 0.1 to 0.5 the next
  year, dropped. Learning which strategies will do well: no better than
  their average, dropped.
- **Underfitting**: six designs and four of the ten published strategies
  were weaker in training than the S&P 500 or the fixed mix and never
  reached the test (long/short time-series momentum, portfolio insurance,
  dual momentum and others), as well as the book's pairs
  and long-short reversal (best training Sharpe -0.12 and 0.04).
- **Small changes** (half the members, other memory lengths, one week of
  delay) move the finalists' Sharpe by at most 0.13 in the loop test and 0.19 in
  training.

## What the borrowing versions did

Raising risk to 10-12% a year gave 15 to 17% a year in 1973-2006 with
smaller drops than the index, but failed the last test: drops of 28 to
32%, past the -25% limit.

## Against the current Atlas

Same weeks, up to 2026-10-22, Sharpe ratio:

| | US 2022 on | Europe | Japan | China | Average |
|---|---|---|---|---|---|
| **Atlas with trend filter** | 0.75 | 0.52 | 0.71 | 0.75 | **0.68** |
| Mix of 4 published | 0.44 | 0.60 | 1.00 | 0.69 | 0.68 |
| Nothing chosen | 0.46 | 0.72 | 0.90 | 0.58 | 0.66 |
| Committee, short | 0.49 | 0.76 | 0.92 | 0.49 | 0.66 |
| Index | 0.55 | 0.55 | 0.69 | 0.03 | 0.45 |

The US column favours Atlas: its filter was added after looking at those
years.

## Limits

- 1973-2006 is rebuilt from index funds, yields and gold prices; costs
  were higher then than the 10 bp assumed, and published rules were partly
  designed on those years.
- The calm/stress detectors (HMM, autoencoder) used in training were
  fitted on prices reaching back before 2006, without any effect on the
  choice of strategies from the test's returns.
- All four markets are now used. Only the live record remains clean.
