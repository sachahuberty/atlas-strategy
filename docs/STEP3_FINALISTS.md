# Step 3 finalists

**Committed before any of them was run on 2022-2026.**
Code: `research/step3/finalists.py` and `final_test.py`.

## What the search found (data through 2021 only)

| Family | Variants | Typical Sharpe (median) | Chance that the best variant is just luck* |
|---|---|---|---|
| Momentum rotation | 19,200 | 0.55 | 34% |
| Risk parity, trend, volatility target | 10,140 | 0.64 | 54% |
| Momentum + minimum variance | 14,400 | 0.62 | 58% |
| Stock-market regimes (trend, HMM, K-Means, autoencoder) | 9,504 | 0.67 | 34% |
| Machine learning, 2010-2021 | 7,056 | 0.75 | 14% |
| Views + optimiser (Atlas recipe), 2010-2021 | 486 | 0.82 | |
| Mean reversion | 216 | 0.36 | 24% |

*Probability of backtest overfitting: how often the best variant on half
of the data falls below the median on the other half. SPY: Sharpe 0.55
on 2008-2021, 0.91 on 2010-2021.

- Averaging settings beats picking the best one.
- HMM and K-Means regimes, z-score dips, ETF pairs, CPPI and volatility
  targets did not help. The autoencoder anomaly score did, but only
  combined with a trend signal (see addendum 2 of the protocol).
- The 2% weekly turnover cap costs a lot: the worst drop of a blend goes
  from -16% to -23% because the book cannot leave risk in time.

## Finalists

Building blocks ("sleeves"), each an average over many settings:

- **E**: S&P 500 and Nasdaq (half each) x trend x calm; the rest in the
  three strongest defensive assets, or cash.
- **R**: risk-weighted assets in an uptrend.
- **M**: momentum rotation with canary assets.
- **H**: the same rotation, ranked by machine-learning forecasts (ridge,
  extra trees, LightGBM, small neural network; 10, 20 and 60 days ahead;
  refitted each January).
- **O**: equilibrium prior + momentum and machine-learning views + mean-
  variance optimiser, the same recipe as the current Atlas.

| # | Finalist | Return | Volatility | Sharpe | Worst drop | Sharpe, costs x3 and one day late |
|---|---|---|---|---|---|---|
| 1 | **Mix of E, R, M, H, equal parts (recommended)** | 10.3% | 8.6% | 1.13 | -15.0% | 1.02 |
| 2 | Growth: E alone | 13.6% | 13.4% | 0.98 | -18.4% | 0.92 |
| 3 | E with the S&P 500 only | 11.4% | 12.3% | 0.90 | -18.5% | 0.84 |
| 4 | Mix of E, R, M (no machine learning) | 10.9% | 9.6% | 1.07 | -14.7% | 0.97 |
| 5 | O alone | 10.2% | 10.0% | 0.97 | -19.9% | 0.90 |
| 6 | Growth mix: half E, the rest R, M, H | 11.5% | 9.9% | 1.10 | -16.0% | 1.00 |
| | SPY | 15.5% | 16.9% | 0.91 | -33.7% | |
| | Permanent portfolio | 7.2% | 6.3% | 1.06 | -10.9% | |

2010-02 to 2021, costs of 10 bp included. Over 2008-2021, E alone has a
Sharpe of 0.90 and E with the S&P 500 only 0.81, against 0.55 for SPY.

## Why number 1 is recommended

It has the best Sharpe of the six, a drawdown under the -20% goal, and
involves the least choice: the four sleeves get equal parts. For more
return with more risk, number 2 is the growth version.

## Known limits, stated before the test

- We already know how markets moved in 2022-2026. The rules never used
  those data, but the choice of ideas and of assets (gold, Nasdaq) could
  still be influenced by it. Finalist 3 drops the Nasdaq to show how much
  depends on it.
- Before 2022, no finalist has a higher return than SPY except over
  2008-2021, where E does (13.4% against 11.0%).
- On 2010-2021 the static Permanent portfolio already has a Sharpe of
  1.06, helped by falling yields.
