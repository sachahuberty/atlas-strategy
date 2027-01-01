# Atlas on Europe, Japan and China: results

Rules fixed beforehand in `docs/REGIONAL_PROTOCOL.md`. Same Atlas, same
settings, local funds, local currency, 10 bp costs. All runs are
reported. Numbers: `reports/regional/*.json`
(`scripts/build_regional.py`).

## Outcome

**Atlas clearly beats the local index in China only.** In Europe and
Japan it earns about half of what the index earns, with smaller drops,
and the two are level once adjusted for risk.

| To 2026-10-22 | Return a year, Atlas / index | Sharpe, Atlas / index | Worst drop, Atlas / index |
|---|---|---|---|
| Europe, from 2014 (STOXX Europe 600) | 4.3% / 8.4% | 0.53 / 0.54 | -23.7% / -35.7% |
| Japan, from 2014 (TOPIX) | 5.5% / 11.6% | 0.72 / 0.67 | -19.1% / -32.7% |
| China, from 2018 (CSI 300) | 6.3% / 1.9% | 0.71 / 0.05 | -6.6% / -42.2% |
| China, from 2015, shorter warm-up | 6.1% / 2.9% | 0.44 / 0.10 | -19.5% / -45.5% |
| *United States, for reference* | *6.4% / 13.6%* | *0.61 / 0.72* | *-19.3% / -33.7%* |

Against the agreed target (better Sharpe than the index, worst drop of
about -20% at most): met in China, met by a hair in Japan, missed in
Europe.

How solid is the Sharpe gap? In a paired bootstrap of the weekly returns
(8-week blocks, 4,000 samples) Atlas has the better Sharpe in 44% of the
samples in Europe, 52% in Japan, 99% in China (from 2018) and 22% in the
United States. So Europe and Japan are ties. In weekly return, Atlas is
behind the index in Japan (p = 0.02) and Europe (p = 0.07); in China the
difference in return is not significant (p = 0.62): the gain there is
lower risk.

## The engine adds nothing to a fixed mix, the trend filter does

| Sharpe (worst drop) | Fixed mix | Atlas without the filter | Atlas |
|---|---|---|---|
| Europe | 0.63 (-21.8%) | 0.61 (-27.2%) | 0.53 (-23.7%) |
| Japan | 0.72 (-17.9%) | 0.67 (-21.0%) | 0.72 (-19.1%) |
| China, from 2018 | 0.46 (-9.6%) | 0.45 (-8.7%) | 0.71 (-6.6%) |
| China, from 2015 | 0.33 (-20.1%) | 0.32 (-20.5%) | 0.44 (-19.5%) |
| United States | 0.50 (-19.7%) | 0.54 (-23.2%) | 0.61 (-19.3%) |

- **Engine.** Without its filter, Atlas has a 0.97 to 0.98 weekly
  correlation with the fixed mix (stocks, bonds, commodities and cash in
  nearly equal parts) in every market, and no better Sharpe in any of
  the three new ones. This is what step 3 had found in the US.
- **Trend filter.** It reduces the worst drop in all four markets and
  raises the Sharpe in three. In Europe it lowers it (0.61 to 0.53):
  most of the gap comes from the rebounds of 2019 (10 points of return)
  and 2023 (6 points), which it joined late. It costs return everywhere
  but in China.
- **Commodities.** They supply nearly half of the fixed mix's return in
  each new market, mostly gold (+12% to +14% a year in local currency).
  Without them its Sharpe falls to 0.52 in Europe, 0.65 in Japan and
  0.16 in China. Part of these results is therefore one good decade for
  gold, not a property of the strategy.

## By period

| Sharpe, Atlas / index | First period | 2022 to 2026 |
|---|---|---|
| Europe | 0.45 / 0.56 (2014-2021) | 0.70 / 0.49 |
| Japan | 0.35 / 0.49 (2014-2021) | 1.18 / 0.95 |
| China | 0.65 / 0.26 (2018-2021) | 0.77 / -0.16 |
| United States | 0.57 / 0.85 (2014-2021) | 0.67 / 0.51 |

Atlas does better than every index since 2022 and worse than three of
the four before. The pattern is the same everywhere, so these markets
count for less than four independent tests.

With costs three times higher Atlas loses about 0.02 to 0.03 of Sharpe.

## Limits

- China: short history, one gold fund, two bond funds, cash at the
  3-month interbank rate (a money market fund pays slightly less).
- Japan: bond returns are computed from official yields, not from a fund.
- The US row comes from the same code (`us_check`). It matches the
  official results (6.3%, 0.60, -19.3%) up to three small differences:
  calendar-year counting, a start moved to the next full week, and the
  list of funds that bounce back, fitted before 2014 instead of on
  2010-2021.
