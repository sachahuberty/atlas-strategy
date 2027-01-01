# Step 2 pre-registration: strategy finalization

**Committed before any result for these candidates exists.** The commit
timestamp is the evidence. The rule, the grid and the single-look
commitment below do not change after results are computed.

## Goal (agreed with Sacha, 2027-01-01)

Net of costs: a higher excess Sharpe than buy-and-hold SPY, with a
maximum drawdown no worse than about -20%.

## What was already known when this was written

- Benchmark and current-strategy results for 2014-2021 and 2022-2026
  (`docs/SOLVER_FIX.md`). On 2014-2021: SPY 0.849 Sharpe, -33.7%
  drawdown; current ATLAS 0.492, -23.2%.
- 2022-2026 was a bad period for bonds and a good one for commodities
  and trend following in general. The candidates below are standard
  textbook ideas, but the choice of ideas cannot be fully blind to that.
- The ETF universe was screened with data through 2021, so 2014-2021
  results carry some hindsight.

## Candidates: 2 x 2 x 2 x 2 = 16

| Lever | Current | Alternative | Why, before seeing results |
| --- | --- | --- | --- |
| Black-Litterman market proxy | `permanent` (25% each of stocks, bonds, commodities, cash) | `sixty_forty` | The prior should resemble the market portfolio. Global wealth is much closer to 60/40 than to 25% commodities and 25% cash. |
| Trend filter | off | An asset is held only if its price is above its 210-trading-day average, otherwise its weight goes to cash (BIL) | 10-month rule (Faber 2007), the best-known simple drawdown control. |
| Volatility target | off (cash share is a solver accident, `docs/SOLVER_FIX.md`) | Cash excluded from max-Sharpe; the book is scaled down to 10% volatility measured over 63 days, rest in cash, never levered | Makes the risk level an explicit choice. |
| Weekly turnover cap | 2% | 10% | At 2%, a full rotation takes most of a year, so no defensive signal can act in time. |

Parameters (210, 63, 10%, 10%) are conventional round numbers and are not
searched. BIL may exceed the 20% per-asset cap when an overlay moves
weight to cash; the cap still binds on every other asset. Everything else
stays at the current config, including the anomaly override, the utility
gate, 10 bp costs and next-day execution.

## Data and metric

Returns through 2021-12-31 only; the harness refuses later data
(`reselection.assert_no_oos_access`). Metric: daily excess Sharpe over
DTB3, net of costs. Folds: the 8 calendar years 2014-2021. Earlier years
are warm-up, following the lesson in `docs/RESELECTION.md` Sec 5.

## Selection rule

1. **Meets the goal:** on 2014-2021 pooled, excess Sharpe above SPY's AND
   maximum drawdown no worse than -20%.
2. **Beats the current strategy:** stability score (mean minus one
   standard deviation of the 8 yearly Sharpes) higher by at least 0.10,
   AND higher yearly Sharpe in at least 5 of 8 years.
3. Among candidates passing 1 and 2, take the highest pooled Sharpe. If
   others are within 0.05 of it, take the one with the fewest changes
   from the current strategy.
4. If none passes 1 and 2, the goal is **not met** and is reported as
   such. The best candidate passing rule 2 and the drawdown limit may be
   described as an improvement, never as meeting the goal.

## Single look

The selected candidate (or, under rule 4, the described one) is run once
on 2022-2026 next to the current strategy and SPY, and reported whatever
it shows. That result cannot change the selection. 2022-2026 is a
contaminated development set, so it can weaken the case but not prove it.
The live record is the only clean test.

Number of trials added to the project's count: 16 (171 before, 187 after).
