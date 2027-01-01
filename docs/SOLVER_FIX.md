# Risk parity solver fix (2027-01-01)

## The bug

`allocation.risk_parity` returned exactly 1/22 per asset on every date.
Its objective (squared deviations of raw risk contributions) is around
1e-6 or smaller on this universe, below SLSQP's default tolerance, so the
solver stopped at its equal-weight starting point. The existing test used
four assets with identical volatility, where equal weight is the right
answer, so it could not see this.

On 40 dates from 2012 to 2026, the "risk parity" book averaged 9.1%
ex-ante volatility. The converged book averages 3.2%.

`allocation.gmv` had a milder version of the same problem: its volatility
was 3.2% above the true minimum on average (relative), 8.2% at worst.

## The fix

- `risk_parity` equalizes risk contribution shares, starting from inverse
  volatility.
- Variance objectives (`gmv`, `tracking_error_min`, `efficient_frontier`)
  are divided by average asset variance and solved to a tight tolerance.
- Non-convergence is logged.
- Six new test cases fail on the previous code.

No config value changed.

## Effect on the backtest

Same snapshot (2026-10-22), same config, costs included. 2022 onward is a
development set, not a clean test (`docs/RESELECTION.md`).

| Window | Series | Ann. return | Ann. vol | Excess Sharpe | Max drawdown |
| --- | --- | --- | --- | --- | --- |
| 2014-2021 | ATLAS before | 5.27% | 9.87% | 0.498 | -23.2% |
| 2014-2021 | **ATLAS fixed** | 5.21% | 9.86% | 0.492 | -23.2% |
| 2014-2021 | Permanent | 3.91% | 7.93% | 0.434 | -19.7% |
| 2014-2021 | S&P 500 (SPY) | 14.66% | 17.00% | 0.849 | -33.7% |
| 2022-2026 | ATLAS before | 9.90% | 10.54% | 0.571 | -15.9% |
| 2022-2026 | **ATLAS fixed** | 9.85% | 10.53% | 0.567 | -15.9% |
| 2022-2026 | Permanent | 9.38% | 8.73% | 0.616 | -13.4% |
| 2022-2026 | S&P 500 (SPY) | 11.91% | 17.25% | 0.508 | -24.5% |
| 2014-2026 | ATLAS before | 6.98% | 10.13% | 0.526 | -23.2% |
| 2014-2026 | **ATLAS fixed** | 6.92% | 10.11% | 0.521 | -23.2% |
| 2014-2026 | Permanent | 5.93% | 8.24% | 0.505 | -19.7% |
| 2014-2026 | S&P 500 (SPY) | 13.63% | 17.09% | 0.720 | -33.7% |

The false risk parity book won the utility gate in only 17 of 669 weeks,
all with a risk-off posture, which is why the backtest barely moves. With
correct books, the Black-Litterman book wins all 669 weeks: the gate no
longer changes any decision.

The risk parity BENCHMARK was wrong in every earlier table. Over
2014-2026 it goes from 6.7% return, 9.2% vol, 0.54 excess Sharpe to 3.6%,
3.5% and 0.46.

## Effect on the live book

The live gate had picked the false risk parity book every week from
2026-11-20, so the live book has been moving toward equal weight in a
risk-off regime. This is an implementation fix, so the live record is
kept as it ran.

## Open question for the strategy stage: how much risk to run

`max_sharpe` keeps the default tolerance on purpose. Its objective is
almost flat in the cash weight: solving it to a tight tolerance improves
ex-ante Sharpe by 0.002%, but moves average cash from 4% to 18% and
ex-ante volatility from 9.6% to 8.3%. The current risk level is therefore
an accident of the solver's starting point. It should become an explicit
choice, such as a volatility target, tested in-sample only.
