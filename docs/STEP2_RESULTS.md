# Step 2 results

Rules fixed beforehand in `docs/STEP2_PREREG.md`. All numbers are net of
10 bp costs.

## Outcome

**The goal is not met.** None of the 16 candidates beats SPY's 0.849
excess Sharpe on 2014-2021. The best reaches 0.660 (60/40 prior), with a
-24.9% drawdown.

Under rule 4, one candidate qualifies as an improvement: the current
strategy plus the **trend filter** (an asset below its 210-day average
goes to cash). It is the only one that beats the current strategy by the
required margin and keeps the drawdown within -20%.

| Window | Strategy | Ann. return | Ann. vol | Excess Sharpe | Max drawdown |
| --- | --- | --- | --- | --- | --- |
| 2014-2021, selection | Current | 5.2% | 9.9% | 0.49 | -23.2% |
| | **Trend filter** | 4.8% | 7.5% | 0.56 | -19.3% |
| | SPY | 14.7% | 17.0% | 0.85 | -33.7% |
| 2022-2026, single look | Current | 9.8% | 10.5% | 0.57 | -15.9% |
| | **Trend filter** | 9.0% | 7.6% | 0.65 | -7.7% |
| | SPY | 11.9% | 17.3% | 0.51 | -24.5% |
| 2014-2026 | Current | 6.9% | 10.1% | 0.52 | -23.2% |
| | **Trend filter** | 6.3% | 7.5% | 0.60 | -19.3% |
| | SPY | 13.6% | 17.1% | 0.72 | -33.7% |

## How to read it

- The trend filter cuts risk by about a quarter and gives up about 0.6
  points of yearly return over the full period. Its average cash share is
  32%.
- Sharpe standard errors are about 0.4 on 2014-2021 and 0.5 on 2022-2026,
  so no Sharpe gap in this table is statistically significant. The weekly
  return difference against the current strategy has p = 0.52 over the
  full period.
- 2022-2026 is a contaminated development set and favored trend rules.
  Beating SPY there is encouraging, not proof.
- A 10% weekly turnover cap lowered the Sharpe ratio in all 8 pairs.
- The volatility target lowered it in 7 of 8 pairs. The open question
  from `docs/SOLVER_FIX.md` (cash share) therefore stays open.

## Status

Every new option is off in `config/config.yaml`. The live strategy is
unchanged. Turning the trend filter on is a strategy change, so it should
come with a decision on restarting the live record.

Files: `step2_grid.csv`, `step2_folds.csv`, `step2_decision.json` and
`step2_single_look.json` in `reports/results/`. The single look applied
the trend filter to the weekly targets recorded in the full backtest; the
same replay reproduces the current strategy's daily returns exactly.
