# Atlas on other markets: protocol

**Committed before any backtest on these markets was run.**

## Question

Sacha asked (2027-01-01) to apply Atlas to Japan, Europe and China and
compare it with each market's index. These markets were never used to
build or tune Atlas, so they say whether its rules carry over.

They are not fully independent evidence: 2020 and 2022 hit every market,
and gold and oil are the same assets everywhere.

## What is run

The live Atlas of 2027-01-01 (trend filter on), with **no setting
changed**. Three things have to be local:

- **The funds.** Local stocks, local bonds, commodities priced in local
  currency, local cash. Where a close equivalent of each of the 22 US
  funds exists (Europe), it is used. List in `config/regional.yaml`.
- **The stock market whose regime Atlas reads**: the local index fund
  instead of ACWI.
- **The funds Atlas treats as bouncing back.** In the US this list was
  fitted on 2010-2021. Here the same rule is applied to prices before the
  test starts, so nothing in the test period is used.

Funds were chosen for their role, history and trading volume only. No
return of a strategy was looked at.

| | Index | Test | Warm-up |
|---|---|---|---|
| Europe (EUR) | STOXX Europe 600 | 2014-01 to 2026-10-22 | 756 days |
| Japan (JPY) | TOPIX | 2014-01 to 2026-10-22 | 756 days |
| China (CNY) | CSI 300 | 2018-01 to 2026-10-22 | 756 days |
| China from 2015 | CSI 300 | 2015-01 to 2026-10-22 | about 350 days |

The end date is that of the official US results. China is run twice
because its bond and gold funds are recent: the main run has the full
warm-up, the second one includes the 2015 crash. Both are reported.

## Comparisons

Every strategy pays 10 bp on turnover. The index is the fund that tracks
it, dividends included, held without trading.

1. **Atlas against the local index**: the main question. Target already
   agreed for the US: a better Sharpe than the index and a worst drop of
   about -20% at most.
2. **Atlas against the fixed mix** (permanent portfolio): does the engine
   add anything to simply holding its four asset classes?
3. **Atlas with and without the trend filter**: was adding it a good
   decision?

Also reported: 2014-2021 and 2022-2026 separately, costs three times
higher, and a Newey-West test of the weekly return differences.

**Whatever the results, they do not change Atlas by themselves**, and
nothing will be tuned on them in this step.

## Data

- Yahoo adjusted closes (dividends included). Errors found by comparing
  each fund with its market are listed in `price_fixes`; they were fixed
  before any backtest. Funds whose history is broken at the source were
  replaced by a twin (1305.T for 1306.T, 1330.T for 1321.T, 1540.T for
  1326.T).
- Japanese bond funds only start in December 2017. Their returns are
  computed from the Ministry of Finance's daily yields, minus 0.1% a year
  in fees. Check: a mix of the 5, 10 and 20 year series follows the fund
  2561.T with a monthly correlation of 0.97 (-3.7% a year against -3.9%,
  March 2020 to November 2026).
- Japanese and Chinese cash is computed from the overnight and 3-month
  interbank rates (FRED), used one month late.
- China has one gold fund and no silver, oil or property fund old enough.
- Returns are in local currency: no exchange rate effect.
