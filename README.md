# ATLAS — All-Techniques Layered Allocation Strategy

[![Tests](https://github.com/sachahuberty/atlas-strategy/actions/workflows/tests.yml/badge.svg)](https://github.com/sachahuberty/atlas-strategy/actions/workflows/tests.yml)

Weekly-rebalanced, regime-aware, multi-signal global asset allocation strategy.
Built as a personal portfolio project on the IE MBDS Algorithmic Trading course material.

**Architecture in one line:** every course technique produces a *view* (regime posture from HMM/K-Means,
mean-reversion z-scores, technical levels, news sentiment) → Black-Litterman fuses views with equilibrium
returns → one SLSQP optimizer produces the portfolio → an autoencoder anomaly score can override to
defensive → everything validated weekly out-of-sample with walk-forward, transaction costs, and an
ablation study per signal.

See `PROJECT_STRUCTURE.md` for the full design document.

## Status

- [x] Stage 1 — scaffold, data layer, universe screener, metrics
- [x] Stage 2 — classical allocations + weekly backtester (baseline)
- [x] Stage 3 — regime detection (HMM primary) + posture switching
- [x] Stage 4 — autoencoder anomaly override
- [x] Stage 5 — mean-reversion views
- [x] Stage 6 — technical/options views + execution timing
- [x] Stage 7 — sentiment views
- [x] Stage 8 — Black-Litterman fusion
- [x] Stage 9 — full walk-forward validation
- [x] Stage 10 — Monte Carlo + stress testing
- [x] Stage 11 — ablation study
- [x] Live 1 — persisted portfolio state + drift reconciliation
- [x] Live 2 — weekly runner + replay parity
- [x] Live 3 — weekly HTML report + scheduled runner
- [x] Live 4 — ANALYSIS_V4 corrections (excess-return prior, posture mapping,
      covariance, anomaly config, decision-lag fix)

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
pip install -e .
set FRED_API_KEY=your_key_here  # free key: https://fred.stlouisfed.org/docs/api/api_key.html
pytest
```

`requirements.txt` is the human-readable top-level dependency list: add or
remove packages here. `requirements.lock.txt` pins the exact version of
every one of those packages' transitive dependencies, resolved in a known-
good `.venv`; CI (`.github/workflows/weekly.yml`) installs from the lock
file, not from `requirements.txt`, so a dependency release can't silently
change an HMM fit or a covariance number between weekly runs. After adding
or bumping a dependency in `requirements.txt`, regenerate the lock in a
clean `.venv`:

```bash
pip install -r requirements.txt && pip install -e .
pip freeze | grep -v "^-e " > requirements.lock.txt
```

then re-add the `; sys_platform == "win32"` marker on `pywinpty` (a
Jupyter-terminal dependency with no Linux wheel; the CI runner is
`ubuntu-24.04`).

## Live automation (weekly runner + report)

The validated backtest is also runnable forward, one week at a time. The
live path never re-implements the decision: it calls the same
`strategy.black_litterman_strategy` and `backtest.size_trade` the
backtest does, and a replay-parity test asserts it reproduces the
backtest's weights for any historical date.

```bash
# Produce one week's allocation (defaults to the most recent completed
# week-end trading day). --dry-run computes and prints without writing.
python scripts/run_weekly.py --dry-run --verbose
python scripts/run_weekly.py --as-of 2026-06-05        # a specific Friday
```

A real (non-dry) run:

- persists post-execution weights to `live/state.json` (atomic; this
  file is the portfolio's memory and is committed as the audit trail),
- writes `live/weekly/<as_of>/{allocation.csv, trades.csv,
  diagnostics.json, report.html}`,
- appends one row to `live/history.csv`,
- and drops a stable copy of the report at `live/report_latest.html`
  (gitignored; used only as the CI artifact).

**The report** (`live/weekly/<as_of>/report.html`) is a single
self-contained HTML research note -- no external CSS/JS, no network, the
chart embedded as a base64 PNG -- so it opens from disk, over email, and
years later, and prints cleanly to PDF. It is a **signal report, not a
trade instruction**, and reads top to bottom as: the book (with the 20%
cap positions flagged), the trade (turnover wanted vs executed vs cap),
what drove it (regime, views, the utility gate, the anomaly check), and
context. Render it directly from a run result via
`atlas.report.render_weekly_report(...)`.

**Exit codes:** `0` traded / already-run, `2` held (stale prices or rf
unavailable -- no trade, state unchanged), `1` failed (unexpected error;
state left byte-identical). Any non-ok outcome mutates nothing.

**Scheduler:** `.github/workflows/weekly.yml` runs the above every
Saturday 02:00 UTC, plus a **Monday 14:00 UTC catch-up run** (external
review Phase B2): when Friday is a market holiday, Saturday's run finds
that week's data stopping before Friday and HOLDS rather than guess, so
nothing ever decides that week unless something runs again. Monday
falls on a new ISO week, so `live.resolve_as_of` resolves back to the
holiday-shortened week's actual last trading day and decides it. On an
ordinary week, Saturday already decided that same date, so Monday's run
is `already_run` -- a true no-op (no history row, no weekly directory,
no report re-render, nothing for the commit step to find). Both crons
are also runnable on demand via *Run workflow*, with an optional
`as_of`. The job needs a `FRED_API_KEY` repository secret (it fails fast
if absent rather than degrading to a false "held"), commits the results
back on any non-failed outcome via a concurrency-guarded job, uploads
the report as a workflow artifact regardless of outcome, and surfaces
held vs traded vs failed as distinct annotations in the Actions tab.

**Risk-free freshness (external review Phase B1):** `rf_as_of` in
diagnostics and the report footer is FRED's own last valid DTB3
observation, not the last price date -- reindexing/ffilling the rf
series onto the price calendar would otherwise mask a stale FRED feed
behind an always-fresh-looking series. `risk_free.max_staleness_days`
(default 7) holds the week (`RiskFreeUnavailableError`, never a silent
`rf=0`) if that observation is older than `as_of` by more than that
many days; DTB3 normally lags 1-2 business days and the worst gap in
the cached 2010-2026 series is 4 calendar days (holiday weekends), so 7
never trips in normal operation.

**Net-of-cost NAV (external review Phase B3):** `live/history.csv`
carries both `book_return` (gross) and `book_return_net` (gross minus
the prior week's executed one-way turnover times
`rebalance.transaction_cost_bps`/1e4 -- the same cost formula
`backtest.run` charges on the trade's execution day). The report's
Context chart plots the net series, labelled "net of 10 bp transaction
costs"; the gross column is kept in the CSV for anyone who wants it.

**Implementation fix (2026-11-20): the anomaly override now persists
across runs.** `strategy.with_anomaly_override` cached its fitted
autoencoder in-process, but every GitHub Actions run is a fresh
process, so weeks **2026-10-30 through 2026-11-13** each refit the
autoencoder from scratch instead of following
`anomaly.refit_frequency_days` the way the backtest does. Fixed by
`anomaly_store.AnomalyModelStore`, which persists the fitted model to
`live/models/anomaly/` (committed, same spirit as `state.json`) and is
anchored at the live start (`fitted_at = 2026-10-23`, next refit due
2027-02-26). The counterfactual check (`reports/results/
live_anomaly_counterfactual.csv`): with the correctly-persisted model,
2026-11-06's override would **not** have fired (recon 2.11 vs.
threshold 5.31) -- that week's turnover-cap-binding event toward GMV
was an artifact of the weekly-refit bug, not a genuine signal. This is
an implementation-fidelity fix, not a strategy change: the override's
design (blend fully to GMV under the turnover cap when flagged) is
unchanged, and the live record is **not** restarted -- the weeks
above stay on the record exactly as they ran, per this project's
standing discipline of keeping every measured result, not deleting
pre-fix weeks (see "Live record restart" below for how that discipline
has already been applied once, to an earlier, unrelated bug).

**Known limitation: the anomaly override is still bound by the 2%
weekly turnover cap.** "Blend fully to GMV" (`anomaly.blend_to_gmv:
1.0`) describes the *target* when flagged, not what gets traded that
week -- the trade is sized by the same `rebalance.max_weekly_turnover`
every other decision is, so reaching a fully defensive book from a
typical starting point takes on the order of 35+ weeks of the override
staying flagged continuously. This almost certainly explains why the
override's own measured marginal OOS contribution has been close to
zero in every ablation (notebook 11, ANALYSIS_V2.md Step 2): it can
rarely move the book far enough, fast enough, to matter. Making the
override cap-exempt, or switching it off, would both be strategy
changes, not implementation fixes -- either needs its own
pre-registered IS-only test (same discipline as `docs/RESELECTION.md`)
and, if adopted, a live record restart, so neither is made here.

**Live record restart takes effect with the first corrected run
(expected: the Monday 2026-10-26 14:00 UTC catch-up cron, deciding
2026-10-23), not 2026-10-21 as originally planned.** Two pre-fix weeks
ended up on the record, for two different reasons. The original funding
decision (2026-10-09) was produced by a **manual "Run workflow"
dispatch on Sunday 2026-10-18 17:35 UTC** (bot commit `aa80a24`) -- the
project's original launch, run before ANALYSIS_V4.md (dated 2026-10-18)
had even found the specification bug, let alone before it was fixed
(`0726ff7`, 2026-10-22); the code was pre-fix simply because the fix
didn't exist yet. The following week's continuation decision
(2026-10-16) was produced by the **Saturday 2026-10-24 02:00 UTC
scheduled cron** (bot commit `04a835d`, completing 06:36 UTC): by then
the fix existed, but Phases 0-3 were still local-only commits, not yet
pushed to `origin/master`, so that run executed the old code too --
same five-asset, 20%-each book both times. Both weeks are now archived
at `live/archive/pre_v4/` (including the full `history.csv` covering
both) as the audit trail, not deleted; `live/state.json` was removed
(`22bea5c`) so the next run funds the book from cash under the
corrected config, verified by dry run to produce a diversified
~21-holding book with no asset above ~6.2%.

**Second live record restart: the trend filter (2027-01-01).** The live
strategy now applies the step 2 trend filter: an asset whose price is
below its own 210-day average is held in cash (BIL) instead. This is a
strategy change, so the live record restarts. The first one
(2026-10-23 to 2026-12-24, ten decisions) is kept at
`live/archive/pre_trend_filter/`, with its last `state.json`. The next
decision (expected: the Monday 2027-01-04 14:00 UTC run, deciding
2026-12-31 because Friday is a holiday) opens the new record with the book
the strategy would hold after its previous 104 weekly decisions
(`live.warm_start_weeks`), not from cash. With a 2% weekly turnover cap
the book depends on its past: on 2026-11-20, a cash start would have given
97% cash and short-term bonds, against 52% for the backtested book, and
the gap would have taken months to close. The fitted anomaly model is kept, so its refit date
does not change. Measured effect and its limits:
`docs/STEP2_RESULTS.md`.

**Config-change guard vs. warning.** Only one setting is a hard guard:
`live.run_once` refuses outright (`STATUS_FAILED`, no mutation) to
trade an initialized book forward if its state's recorded
`black_litterman.excess_return_prior` is missing or differs from the
current config -- the exact gap that let a buggy and a corrected week
both land on this record before the guard existed. Every OTHER config
change is allowed to trade the existing book forward (blocking every
edit would be too strict for routine tuning), but is never silent: a
changed `config_hash` since the book's last decision adds a message to
that week's result, `diagnostics.json`'s `config_changed`/
`previous_config_hash`/`config_hash`, a visible warning in the report's
"What Drove It" section, and an `::warning::` annotation in the Actions
tab. A strategy change that actually matters (Phase C's planned
risk-off-target and cash-mode changes, for instance) should still come
with a deliberate decision, documented here, to either reset the live
record (archive the current book under `live/archive/` and delete
`live/state.json`, as this section describes) or deliberately keep
trading it forward -- this warning is a safety net for noticing an
unplanned change, not a substitute for that decision.

## Dashboard

`python scripts/build_dashboard.py` writes `dashboard/index.html`, one
self-contained page: the current portfolio, why it holds it, what it
traded, the live results of each strategy version and the backtest. The
weekly job rebuilds it after each decision. It only restates what the
runs recorded (`src/atlas/dashboard.py`). When the strategy changes, add
a version and a line to `dashboard:` in `config/config.yaml`; the page
itself does not change.

## Results

> **Trend filter on (2027-01-01).** Current strategy, 2014 to 2026-10-22,
> net of costs: 6.3% a year, excess Sharpe 0.60, worst drop -19.3%. On 2022-2026 alone: 9.0% a year, excess Sharpe 0.65, worst drop -7.7%. Before the filter,
> 2014-2026 was 6.9% a year, Sharpe 0.52, worst drop -23.2%. The S&P 500
> still has the higher Sharpe over 2014-2026 (0.72), with a worst drop of
> -33.7%. Source: `reports/results/summary.json`.

> **Risk parity solver fix (2027-01-01).** `risk_parity` had always
> returned equal weights because its optimizer never moved. Fixed and
> re-measured: ATLAS's 2014-2026 excess Sharpe goes from 0.526 to
> **0.521** (Permanent 0.505, S&P 500 0.720). Every `risk_parity`
> benchmark row below predates the fix and is really an equal-weight
> book, and `gmv` rows are slightly off. Current numbers, and the effect
> on the live book: **`docs/SOLVER_FIX.md`**. Rebuild them with
> `python scripts/build_results.py`.

> **Contamination notice (2026-11-01, corrected 2026-11-20).** The
> 2022-2026 OOS window below has been looked at, directly or
> indirectly, by roughly 171 configuration choices across this
> project's history (module ablations, turnover/gate sensitivity, and
> a dedicated IS-vs-OOS re-selection task) -- it is a development set,
> not a held-out test, and no Sharpe comparison on it should be read
> as a confident ranking. The corrected deflated Sharpe ratio for the
> CURRENT (live) config's OOS excess Sharpe is **~0.72** (PSR with no
> trial correction ~0.90) -- previously misreported here as ~0.62,
> which was actually `phase2`'s value (the IS-selected, not-adopted
> candidate from `docs/RESELECTION.md`'s re-selection task), not the
> current config's; both were separately misreported as ~0.98 before
> that, due to a units bug. Full detail, both configs' corrected
> statistics, and the re-selection outcome: **`docs/RESELECTION.md`**.
> **Update (2027-01-01):** the trend filter was chosen after looking at
> data up to 2026-10-22, so the clean record of the current strategy
> starts with its restart at the 2026-12-31 decision. What follows
> describes the first record, now archived.
> **The only clean record is the live book from 2026-10-23 onward**:
> no data from after that date has been used to choose any setting in
> this project, which is exactly why the live record from that date on
> is the one number here that isn't a product of looking at the thing
> it's trying to measure.

**Re-selection outcome, in one paragraph:** a leakage audit found that
four of this project's config choices (V3/V5 on/off, turnover cap,
gate risk-aversion) had been made partly by looking at 2022-2026
performance. A dedicated task re-derived each one from 2010-2021
(in-sample) data only, under a rule fixed in advance
(`docs/RESELECTION_PREREG.md`). Two of four historical choices held up
IS-only (V3 off, gate A=2); two did not (the pre-registered rule
would adopt V5 and tighten turnover to 1%), but neither was adopted --
V5's apparent IS edge turns out to come entirely from four 2010-2013
cold-start years and loses money IS over 2014-2021, and the 1% cap's
edge is noise-sized. The current config was kept, on IS-only grounds,
not because of the OOS result. Full reasoning, including the
pre-registered rule's own weaknesses this exposed: `docs/
RESELECTION.md` Section 4-5.

**Start here: the corrected numbers.** ATLAS's results were affected by
a Black-Litterman specification bug (ANALYSIS_V4.md Sec 2.1, found
2026-10-18) that produced an unintended high-volatility/commodity tilt
masquerading as signal. The table below is the corrected pipeline --
`black_litterman.excess_return_prior: true` plus the posture-mapping
fix -- which is the current default config and the basis for every
claim in this README going forward. The pre-fix ("deployed") numbers
that drove this project's earlier headlines are kept, in full, in the
"History" subsection below, not deleted -- they are simply no longer
the live story.

### ANALYSIS_V4: the corrected numbers, all three windows

Independently re-measured here (not copied from ANALYSIS_V4.md) by
re-running the shipped decision/backtest code itself
(`strategy.black_litterman_strategy`, `backtest.run`, no separate
harness) over a single continuous 2010-2026 walk, sliced into
IS/OOS/full for reporting. V2 (mean-reversion) and the anomaly override
are omitted here to match ANALYSIS_V4's own harness (both independently
measured near-zero marginal contributors in the stage-11 ablation
below) -- expect small differences from both ANALYSIS_V4's numbers and
the project's other OOS tables for that reason, not exact matches.
Every arm below reuses the exact same `config.yaml` except the one flag
or method named.

| Window | Strategy | Ann. return | Ann. vol | Excess Sharpe | Max drawdown | Avg weekly turnover |
| --- | --- | --- | --- | --- | --- | --- |
| IS 2014-2021 | permanent | 3.91% | 7.9% | 0.433 | -19.7% | 0.5% |
| IS 2014-2021 | deployed (the bug) | 4.24% | 13.5% | 0.323 | -31.5% | 1.7% |
| IS 2014-2021 | **corrected (current default)** | **5.31%** | **10.0%** | **0.496** | **-23.5%** | **1.0%** |
| OOS 2022-2026 | permanent | 9.86% | 8.8% | 0.659 | -13.4% | 0.7% |
| OOS 2022-2026 | deployed (the bug) | 14.18% | 14.4% | 0.716 | -16.6% | 1.5% |
| OOS 2022-2026 | **corrected (current default)** | **10.68%** | **10.7%** | **0.632** | **-15.9%** | **1.0%** |
| full 2014-2026 | permanent | 6.04% | 8.3% | 0.520 | -19.7% | 0.6% |
| full 2014-2026 | deployed (the bug) | 7.76% | 13.8% | 0.472 | -31.5% | 1.6% |
| full 2014-2026 | **corrected (current default)** | **7.23%** | **10.2%** | **0.547** | **-23.5%** | **1.0%** |

**Corrected, ATLAS ties Permanent over the full 12-year period (excess
Sharpe 0.547 vs. 0.520) at a meaningfully shallower drawdown than the
deployed version (-23.5% vs. -31.5%), though still somewhat deeper than
Permanent's own (-19.7%).** The OOS "alpha" is gone (excess Sharpe 0.716
-> 0.632, now *below* Permanent's 0.659 in that window) because it was
never alpha -- it was the volatility tilt, and OOS 2022-2026 is exactly
the window that tilt happened to pay in. The IS number improves
instead (0.323 -> 0.496) for the same reason: the tilt was punished
there, and removing it removes the punishment too.

Each fix's marginal effect in isolation (excess Sharpe; B and C are
each "deployed + that one fix", X stacks the mapping fix since the
excess-return fix only matters once the regime view can actually
reach `risk_off`, matching ANALYSIS_V4's own arm definitions):

| Arm | IS exSharpe | OOS exSharpe | Full exSharpe |
| --- | --- | --- | --- |
| permanent (benchmark) | 0.433 | 0.659 | 0.520 |
| A. deployed (the bug) | 0.323 | 0.716 | 0.472 |
| B. + posture-mapping fix | 0.320 | 0.703 | 0.466 |
| C. + correlation-shrinkage covariance | 0.321 | 0.727 | 0.475 |
| X. B + excess-return fix | 0.498 | 0.540 | 0.514 |
| **ALL fixes (current default config)** | **0.496** | **0.632** | **0.547** |

B and C alone barely move the number either direction on the BUGGY
(deployed) pipeline -- consistent with ANALYSIS_V4's own finding there.
**But `ledoit_wolf_corr`'s effect on the CORRECTED pipeline is not
negligible.** Comparing X (B + excess-return fix, plain `ledoit_wolf`)
against ALL (X + `ledoit_wolf_corr`) above: IS 0.498 -> 0.496 (~0 , as
before), but **OOS 0.540 -> 0.632 (+0.092)** and full 0.514 -> 0.547
(+0.033). `ledoit_wolf_corr` was adopted on CORRECTNESS grounds, not
this number -- it preserves each asset's own sample variance instead of
shrinking it toward the universe average (plain `ledoit_wolf` measured
a ~12.8x inflation of BIL's volatility, ANALYSIS_V4 Sec 2.4), which is
true regardless of which window is measured. But because the OOS effect
is this large, **part of the corrected pipeline's OOS headline (0.632)
rests on a change whose measured benefit shows up only in the window
that has been observed many times** (ANALYSIS_V4.md Sec 7's
validation-discipline note) -- so the more conservative X-arm's own OOS
number (0.540, plain `ledoit_wolf`) is reported alongside it here for a
reader who wants that reading instead. X (the excess-return fix) is
still the one correctness fix that matters on its own regardless of
covariance method: it moves the number in both directions at once --
down OOS, up IS -- exactly as the volatility-tilt explanation predicts.

Average weight by asset class also tells the story (full period):

| Asset class | permanent | deployed (the bug) | corrected |
| --- | --- | --- | --- |
| equity | 26.7% | 52.3% | 43.8% |
| fixed_income | 26.7% | 8.1% | 28.0% |
| commodity | 26.7% | 26.5% | 23.7% |
| cash | 20.0% | 12.1% | 4.4% |
| real_estate | 0.0% | 1.1% | 0.1% |

The deployed pipeline nearly doubled Permanent's equity weight and
starved fixed_income to a third of its anchor share -- a volatility
bet, not a view. Corrected, the book still tilts away from the naive
25/25/25/25 anchor (less cash, more equity than Permanent), but
fixed_income is back near its anchor weight instead of being starved,
and the tilt is no longer simply "whatever is most volatile."

**No number above disagrees with ANALYSIS_V4.md's own reference table
(Sec 4) by more than ~0.02 excess Sharpe** -- several in-sample
max-drawdown figures match to the decimal (B: -31.1%, C: -31.4%, both
exact matches here), arm X's full-period max drawdown matches exactly
too (-21.1% both), and arm X's full-period excess Sharpe (0.514 in
ANALYSIS_V4.md, 0.514 measured independently here) agrees to three
decimal places despite the two harnesses being built separately.

### History: results before the ANALYSIS_V4 correction (kept as evidence)

**Everything in this subsection was measured on the BUGGY (deployed)
pipeline** -- Black-Litterman's equilibrium prior treated as a total
return, double-subtracting the risk-free rate (ANALYSIS_V4.md Sec 2.1).
It is kept verbatim, not deleted, per this project's standing
discipline of keeping every measured result; it is no longer the
current headline, which is the corrected table above.

Out-of-sample, cost-inclusive, 2022-01 to 2026-07 (notebook 09),
current state after all of DIAGNOSTIC.md's Tier-1, Tier-2, Tier-3, AND
ANALYSIS_V2.md's Step-1/Step-2 fixes (V3 disabled, cash exclusion
reverted, a real risk-free rate, the utility gate recalibrated from
A=5 to A=2, HMM `n_states` selected by BIC, V2 restricted to
per-asset hit-rate-eligible tickers, classical benchmarks capped at
the same 20% per-asset limit the strategy faces, V5 dual momentum
implemented and tried, then disabled once the stage-11 ablation
measured it). **Development-set OOS, not virgin OOS** -- with ~4.5
years of daily data the standard error on a Sharpe estimate is
roughly ±0.22, so most rows here are within one SE of each other and
should not be read as a confident ranking.

| Strategy | Sharpe | Excess Sharpe (vs. T-bill) | Max drawdown | Ann. vol |
| --- | --- | --- | --- | --- |
| permanent | 1.07 ± 0.22 | 0.62 | -13.4% | 8.8% |
| **black_litterman (frozen)** | **0.95 ± 0.22** | **0.68** | -16.7% | 14.7% |
| risk_parity | 0.86 ± 0.22 | 0.45 | -16.5% | 9.8% |
| black_litterman (bucket-level) | 0.82 ± 0.22 | 0.41 | -16.2% | 9.7% |
| hrp | 0.83 ± 0.22 | -0.29 | -9.2% | 3.5% |
| gmv | 0.74 ± 0.22 | -0.51 | -8.1% | 3.2% |
| max_sharpe_static | 0.65 ± 0.22 | -0.07 | -13.6% | 5.5% |
| sixty_forty | 0.63 ± 0.22 | 0.28 | -22.5% | 11.5% |

Momentum (V5) was implemented, IS-tuned, and tried in the fusion
(ANALYSIS_V2.md Step 1) -- and it was a real, measured regression
(`black_litterman (frozen)` fell from Tier 3's 0.90 to 0.72). The
formal stage-11 ablation (Step 2, excess Sharpe as the primary
metric) confirmed why on its own dedicated terms: V5's marginal
contribution was **-0.236 excess Sharpe**, the single largest
negative effect ever measured in this project's ablation study,
exceeding V3's original -0.265 in relative terms. `modules.
momentum_view` is now `false`, the same measured-negative -> disabled
treatment V3 got in Tier 1. With momentum off, `black_litterman
(frozen)` is back to clearing every classical benchmark except
`permanent` -- Sharpe 0.95, excess Sharpe 0.68, essentially recovering
(and modestly exceeding, mostly via ordinary calendar drift as a few
more trading days entered the dataset between runs) Tier 3's
pre-momentum reading. Momentum's module, tests, and full negative
result all stay in the codebase -- an implemented-and-rejected signal
family is exactly the kind of evidence this project's methodology is
built to produce. **On an excess-return basis (net of the T-bill
rate, which averaged ~3-4% through this window), `hrp` and `gmv`
still don't beat cash at all** -- their excess Sharpes are negative.

#### Is there real alpha? No -- ANALYSIS_V4 traced it to a bug (2026-10-18)

**Correction, read this first:** the section below this note was written
before ANALYSIS_V4.md found that Black-Litterman's equilibrium prior
(`Pi = delta*Sigma*w_mkt`, an EXCESS return) was being treated as a
TOTAL return: `strategy.black_litterman_strategy` overrode `cash`'s
near-zero prior to the risk-free rate, then `max_sharpe`/`utility_select`
subtracted the risk-free rate a SECOND time from every asset's
already-excess expected return. With T-bills near 4%, only the
highest-volatility assets' inflated implied excess return survived that
double subtraction -- the pipeline was, to first order, "hold whatever
is most volatile up to the 20% cap," not expressing any of its views.
Across 2014-2026 the deployed strategy's per-asset weight carries a
**+0.67 Spearman rank correlation with that asset's own volatility**
(independently reproduced here over a continuous `backtest.run` from
2010-2026; ANALYSIS_V4's own harness measured **+0.85** on a different
window/omitted-module combination -- same conclusion, different
magnitude). Fixed and corrected, that correlation **flips to -0.22**.

That accidental high-volatility, commodity-heavy tilt is what the
"alpha" below actually was: commodities returned **-2.2%/yr in
2014-2021** (ATLAS lost to Permanent, see the next section) and
**+21.0%/yr in 2022-2026** (ATLAS beat it, see the table just below) --
the same unpriced bet, paid in one window and punished in the other,
not persistent skill. **The honest conclusion is that the signals add
little measurable edge over the anchor; the unintended volatility bet
happened to pay off in 2022-2026.** The two sections below (the
risk-matched alpha claim, and its IS reversal) are kept verbatim as the
original, independently-reproduced evidence for this -- not deleted,
per this project's standing discipline of keeping every measured result
-- followed by the corrected numbers in the section above this History
subsection. `black_litterman.excess_return_prior` (default `true`) is
the fix; `false` reproduces the bug exactly for side-by-side comparison.
See `ANALYSIS_V4.md` Sec 2.1 for the full derivation and the live run
that surfaced it (42% of portfolio risk in one silver ETF, 19 of 22
assets expected to lose to cash).

---

Total Sharpe alone can't answer whether ATLAS adds genuine skill or
just takes more risk than `permanent` and gets paid for it the way
any levered position would -- Sharpe is leverage-invariant, so it
can't distinguish the two. The fair test (ANALYSIS_V2.md Sec 2): lever
`permanent`, financed at the prevailing T-bill rate, up to **ATLAS's
own realized volatility**, and compare returns at that matched risk
level.

| | Ann. return | Ann. vol | Excess Sharpe | Max drawdown |
| --- | --- | --- | --- | --- |
| permanent (unlevered) | 9.51% | 8.8% | 0.62 | -13.4% |
| permanent, levered 1.67x to ATLAS's vol | 12.81% | 14.7% | 0.62 | -22.1% |
| **black_litterman (frozen) -- ATLAS** | **13.74%** | **14.7%** | **0.68** | **-16.7%** |

**ATLAS's alpha over the risk-matched benchmark is +0.93% per year.**
Levering `permanent` financed at `rf` leaves its excess Sharpe exactly
unchanged (0.62 -> 0.62, confirming leverage-invariance holds in
practice on this real, discretely-compounded series, not just in
theory) -- so the fact that ATLAS's excess Sharpe (0.68) clears the
levered benchmark's is a real, positive gap, not an artifact of taking
more risk. A second, independent point in ATLAS's favor: at the *same*
volatility, ATLAS's max drawdown (-16.7%) is meaningfully shallower
than pure leverage's (-22.1%) -- the extra risk ATLAS takes is
regime-aware and gated, not just uniformly scaled up. This is a
materially better result than ANALYSIS_V2.md's original finding
(+0.02%/yr, statistically indistinguishable from zero), because that
number predated Tier 3's refinements and V5's correct rejection --
this project's own pipeline has genuinely improved since. It does not
overturn the headline that unlevered `permanent` still posts the
higher total Sharpe (1.07 vs. 0.95) -- it takes much less risk to get
there -- but it does answer the harder, fairer question: once risk is
matched, ATLAS's extra return now reflects real, measured, if modest,
skill.

**All of the above is superseded by the corrected numbers in the
section before this History subsection** -- once the double-counted
risk-free rate is fixed, the OOS "alpha" claimed here is gone (excess
Sharpe 0.716 -> 0.632) because it was never alpha, it was the
volatility tilt described above.

#### Does the alpha survive out of its window? No -- and that is the honest headline (ANALYSIS_V3.md Sec 3)

The alpha claim above is real *in the OOS window*, but it is exactly
that: a property of 2022-2026, not a property of the strategy. Running
the identical frozen pipeline over 2014-2021 (independently
reproduced from this repo's own cached data, not copied from the
external review that first raised this) gives a very different
picture:

| 2014-2021 (in-sample) | Ann. return | Ann. vol | Excess Sharpe | Max drawdown |
| --- | --- | --- | --- | --- |
| permanent | 3.73% | 7.4% | **0.43** | **-18.5%** |
| black_litterman (frozen) -- ATLAS | 4.10% | 13.3% | 0.31 | **-31.1%** |

**In-sample, ATLAS narrowly beats permanent on raw return (4.10% vs.
3.73%) but loses decisively on the metric that actually matters --
excess Sharpe (0.31 vs. 0.43) -- while taking on a max drawdown nearly
double permanent's (-31.1% vs. -18.5%).** This is the same
"regime-dependent, not persistent" shape DIAGNOSTIC.md's original
IS/OOS reframe found for `permanent` vs. `GMV` (Sec 5.3 below): a
number that looks compelling in one window and reverses in the other.
The honest, publishable claim is not "ATLAS has alpha" -- it is
**"ATLAS beat a risk-matched Permanent in 2022-2026 and lost to it in
2014-2021."** Both windows are kept, neither is cherry-picked, and the
in-sample result is the real out-of-sample test this project's own
"development-set OOS, not virgin OOS" framing (top of this subsection)
already flagged as necessary. **This IS/OOS reversal is also explained
by the bug**: the corrected IS excess Sharpe (0.496, see the table
above this History subsection) now narrowly beats Permanent's (0.433)
instead of losing to it, because the same unpriced volatility bet that
helped OOS hurt IS.

### Self-calibrating delta: tested, and it makes things worse in both windows (ANALYSIS_V3.md Sec 4/6.2)

`black_litterman.delta=2.5` is the textbook equity-market-calibrated
constant, but this project's "market" (the `permanent()` proxy fed
into `equilibrium_returns`) is a 25%-equity, ~8% vol multi-asset
blend -- a fixed equity delta on a much lower-vol market understates
the implied equilibrium risk premium, and does so more severely as
real rates rise. `allocation.implied_risk_aversion` implements the
textbook fix (delta = trailing market excess return / trailing market
variance, recomputed weekly, config-gated via `black_litterman.
delta_mode: self_calibrating`) rather than picking a bigger fixed
constant.

**Honest result: self-calibrating delta measured worse in BOTH
windows, more decisively than a bigger fixed constant would have.**

| | OOS excess Sharpe | OOS max drawdown | IS (2014-2021) excess Sharpe | IS max drawdown |
| --- | --- | --- | --- | --- |
| delta = 2.5 (fixed, current) | **0.69** | -16.7% | **0.31** | -31.1% |
| delta = self-calibrating | 0.42 | -19.8% | 0.17 | -33.7% |

**Why, mechanically:** sampling `delta_t` across all 658 weekly
decisions from 2014-2026, it ranges from **-13.2 to +22.1** (vs. the
stable constant of 2.5) and is **negative in 199 of 658 weeks
(30%)**. A negative delta doesn't just miscalibrate the equilibrium
prior's *size* -- it inverts its *direction*: `Pi = delta * Sigma *
w_mkt` means a negative delta tells the model that riskier,
higher-covariance assets should have *lower* expected returns than
safer ones, backwards from the CAPM logic Black-Litterman's
equilibrium anchor exists to encode. This happens whenever the
trailing 3-year market-proxy return dips below the risk-free rate --
not a rare edge case at this window length, but a real ~30% of the
time in both the IS and OOS samples. Realized trailing returns are a
much noisier estimator than the constant Black-Litterman was designed
to replace them with in the first place; self-calibrating delta
re-introduces exactly the estimation-error problem BL's equilibrium
prior exists to avoid.

`black_litterman.delta_mode` stays `fixed` (the default) on this
measurement -- not adopted, per this project's standing rule that a
lever is only adopted when it's measured to help, and this one
measured to hurt both windows plainly. The module, the config flag,
and this negative result all stay in the codebase, same treatment as
V2/V3/V5.

### What changed, in order, each re-validated by re-running the full frozen OOS walk-forward

Every entry below is kept regardless of which direction it moved the
number -- **the measured V3 regression, the V2 result, and the
cash-exclusion regression are the most valuable evidence in this
project**, not failures to edit out.

1. **V2 unit-mismatch fix: did not improve Sharpe** (0.8348, vs. 0.8564
   pre-fix). Once mean-reversion's view is correctly scaled to be
   comparable to the other view families, its net contribution is
   still marginally negative -- consistent with stage 5's own event
   study, which found reversion hit rates above chance for some
   assets and below chance for others.
2. **Turnover cap restored to the S4 convention (2%, from stage 9's
   grid-frozen 1% where the no-trade band equaled the cap): the
   single largest improvement up to that point, Sharpe rising from
   0.8348 to 0.8969.** Stage 11's ablation had flagged this precisely
   in advance: a stability-penalized grid applied to a risk-control
   cap will always buy stability with paralysis.
3. **Cash excluded from `max_sharpe`'s universe (REVIEW.md's
   recommendation): made performance meaningfully worse** (Sharpe
   0.7265, down from 0.8969) -- the opposite of the hypothesis that
   this would "un-mute" risk-taking. A gate census proved the
   mechanism: cash wasn't just riding a Sharpe-ratio degeneracy, it
   was the *variance anchor* that let the max-Sharpe book win the
   utility gate at all. With cash allowed, it won 239/239 OOS weeks;
   excluded, 0/239 -- the whole pipeline silently became plain GMV.
4. **DIAGNOSTIC.md Tier 1 (independently re-derived from the repo's
   own cached data, not the notebooks): V3 disabled** (`modules.
   technical_view: false`, measured -0.265 marginal Sharpe, the
   largest effect of any module) **and the cash exclusion from step 3
   reverted** -- it was the wrong remedy; the right one is pricing
   cash properly.
5. **A real risk-free rate (FRED DTB3) replaces `rf=0` throughout:**
   threaded into `sharpe`, `utility`, `max_sharpe`, and overriding the
   cash bucket's equilibrium prior (which was ~0.1%/yr by construction
   for a near-zero-covariance asset, versus BIL's realized ~3.9%/yr).
   This fixes the cash degeneracy at its mathematical source instead
   of deleting the asset.
6. **DIAGNOSTIC.md Tier 2 item 4: the utility gate itself was
   ablated** (notebook 11: gate on/off, and risk-aversion A in
   {2, 5, 10}), confirming DIAGNOSTIC.md's diagnosis that the gate,
   not the fusion pipeline, was the dominant bottleneck. A=5 let GMV
   win the gate 236/236 sampled OOS weeks; **A=2 measured the single
   largest Sharpe improvement in the whole ablation** (0.8330 ->
   0.9863 on the ablation's own shorter harness). A `vol_floor`
   alternative gate (reject max-Sharpe only if its vol exceeds a
   band around GMV's) was also measured and did not help -- identical
   to A=5, since it produced the same GMV-every-week outcome.
   `black_litterman.risk_aversion_for_utility_gate` was recalibrated
   5 -> 2 in `config.yaml` on this evidence.
7. **DIAGNOSTIC.md Tier 2 item 5: a bucket-level allocation layer**
   (`src/atlas/buckets.py`, `strategy.
   bucket_black_litterman_strategy`) was built and wired in for
   comparison, on the reasoning that ~22 assets are really 4-5
   correlated bets and per-asset covariance/return estimation is
   mostly noise. Kept alongside, not instead of, the asset-level
   path (`modules.bucket_level` documents which is "current" without
   deleting either) -- see the Tier-2 result below for how it
   performed once actually measured on this repo's full pipeline.
8. **DIAGNOSTIC.md Tier 3 action 6: per-asset V2 hit-rate gate.**
   `meanreversion.hit_rate_eligible_tickers` restricts V2's view to
   only tickers whose own historical hit rate clears
   `meanreversion.min_hit_rate` (0.55, IS-only, frozen for OOS like
   `lookback_days`/`entry_z`). Found 8 of 22 tickers eligible (`ACWI,
   GLD, HYG, IWM, QQQ, SPY, VNQ, VTI`).
9. **DIAGNOSTIC.md Tier 3 action 7: HMM `n_states` selected by BIC.**
   `regimes.hmm_bic_curve` fits a candidate HMM at each `n_states` in
   {2..6} and scores by hmmlearn's own `.bic()`; the IS-only argmin is
   **4** (previously a fixed, untuned 3).
10. **DIAGNOSTIC.md Tier 3 action 8: benchmarks capped like the
    strategy.** `allocation.permanent`/`sixty_forty` gained an optional
    `cap` parameter (default `None`, unchanged behavior everywhere
    except where a caller opts in); notebook 09's benchmark comparison
    now passes `cap=constraints.per_asset_cap` so `permanent`'s
    single-ticker `cash` bucket (previously an uncapped 25%) faces the
    same 20% limit every optimizer in this project already respects.
11. **ANALYSIS_V2.md Step 1: V5 dual momentum added to the fusion --
    made performance meaningfully worse** (Sharpe 0.9029 -> 0.7172).
    `src/atlas/momentum.py` implements Antonacci-style dual momentum:
    a relative leg (12-1 cross-sectional rank within each bucket) and
    an absolute leg (a bucket only gets a positive relative view if
    its own trailing return beats the risk-free rate; otherwise every
    member gets a flat negative view). IS-only grid search (2010-2021,
    a pure vectorized rank-spread test, no model fitting) selected
    `lookback_days=189, skip_days=0, top_fraction=0.5`, frozen for
    OOS. A 12-week gate census (`momentum_view` on vs. off, same
    frozen pipeline otherwise) shows the mechanism: in most sampled
    weeks the same book still wins the utility gate, but its
    composition differs substantially (mean L1 weight difference
    0.69) since V5's view reshapes `mu_BL` every week it fires; in 2
    of 12 sampled weeks -- both inside 2022's rate-hike/bond-selloff
    stretch -- the gate's choice itself flips from the max-Sharpe book
    to the defensive `risk_parity` book, driven by the absolute leg's
    flat negative view firing across most buckets simultaneously
    during a broad selloff. This is a different failure mode from V2
    (measured ~zero, too weak to matter) or V3 (a clean, uniform
    negative): V5 is a believable, mechanically-explained signal that
    materially reshapes the book and occasionally flips the gate, and
    on this OOS window that reshaping cost return. Kept in the
    codebase and left `modules.momentum_view: true` pending the
    stage-11 ablation's formal marginal-contribution number (next
    step) rather than disabled on this one frozen-pipeline reading
    alone.
12. **ANALYSIS_V2.md Step 2: the stage-11 ablation, re-run with excess
    Sharpe as the primary metric and V5 included, confirmed item 11's
    reading and gave it a number -- momentum's marginal contribution
    is -0.236 excess Sharpe, the largest negative effect of any module
    ever measured in this study.** The ablation harness itself needed
    modernizing first (it predated Tier 1-3 entirely: no `rf_series`,
    no `meanrev_eligible`, untuned HMM `n_states`), which also
    revealed V1 remains the clearest positive contributor (+0.081
    excess Sharpe), V2 stays ~neutral, V3/V4 are now structural
    no-ops (V3 already off, V4 never wired in), and the anomaly
    override never fired at all in this exact window. On V5's
    measurement, `modules.momentum_view` is now `false` -- the same
    measured-negative-by-ablation -> disabled treatment V3 got in
    Tier 1, not a new rule.
13. **ANALYSIS_V2.md Step 3: the risk-matched (levered-permanent)
    benchmark row.** See "Is there real alpha?" above for the full
    table and writeup -- the short version: levering `permanent` to
    ATLAS's own volatility and comparing returns at that matched risk
    level finds ATLAS earning **+0.93% per year of real alpha**, a
    genuine improvement over ANALYSIS_V2.md's original ~+0.02%/yr
    (statistically indistinguishable from zero), reflecting the
    pipeline's own progress since that number was computed.
14. **ANALYSIS_V2.md Step 4: config/behavior mismatches that were
    quietly making the config lie about the experiment, fixed.**
    `modules.execution_timing` set `false` (`phase_flags_fn` has never
    once been passed into `backtest.run` from notebook 09's canonical
    OOS walk-forward, and it keys off V3's resistance zones, which are
    off anyway -- the flag claimed a feature was live that never ran).
    `modules.sentiment_view` set `false` (V4 is structurally absent
    from `black_litterman_strategy`'s view_sets regardless of this
    flag; live/forward use goes through `with_sentiment_view` directly
    and doesn't read it). `regimes.hmm.n_states` set to **4**, not 3:
    `regimes.hmm_bic_curve`'s IS-only selection has consistently picked
    4 across every re-run this stage, but that selection was only ever
    applied to an in-memory `frozen_cfg`, never written back to
    `config.yaml` -- leaving the on-disk default silently wrong while
    the README claimed `n_states` was "selected by BIC." A stale
    `regime_posture.yaml` comment referencing "stage 8 will swap this"
    (stage 8 shipped many commits ago) was also corrected to describe
    what's actually true: those posture methods belong to the
    superseded `regime_switching_strategy`, not the current pipeline.
    None of these changes affect the frozen OOS number -- `n_states=4`
    was already what every notebook 09/11 run since Tier 3 has used in
    practice; this just makes `config.yaml` stop contradicting it.
15. **ANALYSIS_V2.md Step 5: deliverable hygiene.** New `src/atlas/
    plotting.py` (`equity_curves`, `drawdown_curves`,
    `weight_evolution`, `marginal_contribution_bars`, 6 tests) replaces
    hand-rolled matplotlib in notebook 09's chart cells; the four
    canonical figures now export to `reports/figures/` and a
    machine-readable `results_summary.json` (comparison table,
    risk-matched alpha, every frozen parameter) to `reports/results/`
    -- both were empty placeholders before. `strategy.py`'s superseded
    stage 3/5/6 wrappers (`regime_switching_strategy`, `with_
    meanreversion_tilt`, `with_technical_view`, `technical_phase_
    flags`) moved to `strategy_legacy.py` with their tests
    (`test_strategy_legacy.py`), and every notebook that referenced
    them updated to import from the new location. Stage 4/7
    (`with_anomaly_override`, `with_sentiment_view`) stayed in
    `strategy.py` -- both are still live, not superseded, despite
    ANALYSIS_V2.md's "stages 3-7" framing grouping them with the
    others. **Scope note:** `plotting.py` was wired into notebook 09
    only; notebook 11's equity-curve and marginal-contribution charts
    still hand-roll the same patterns -- a natural, low-risk follow-up
    not done in this pass given the time budget.
16. **ANALYSIS_V3.md Sec 3: the alpha claim qualified with its IS
    counterpart.** See "Does the alpha survive out of its window?"
    above -- independently reproduced, not copied from the review that
    raised it: ATLAS beats `permanent` on raw return but loses on
    excess Sharpe and drawdown over 2014-2021, the mirror image of the
    OOS story. Both windows are reported; neither is cherry-picked.
17. **ANALYSIS_V3.md Sec 4/6.2: self-calibrating delta, implemented
    and measured -- makes things worse in both windows.** See "Self-
    calibrating delta" above for the full mechanism (delta went
    negative in 30% of the 658 weeks sampled, inverting the
    equilibrium prior's direction, not just its size). `black_
    litterman.delta_mode` stays `fixed`; the self-calibrating path,
    its tests, and this negative result all stay in the codebase.
18. **ANALYSIS_V4.md Sec 2.1/6 Tier 1 action 5: the risk-free rate was
    being subtracted twice, and it explains the "alpha" above.** The
    live system's first run surfaced it (42% of portfolio risk in one
    silver ETF, a book the model's own utility gate rated as barely
    beating cash); tracing it back found `black_litterman_strategy`
    treating the equilibrium prior (already an excess return) as a
    total return. Fixed via `black_litterman.excess_return_prior`
    (default `true`; `false` reproduces the bug for comparison) -- see
    "ANALYSIS_V4: the corrected numbers, all three windows" above for
    the full re-measurement. Two smaller, independent correctness
    fixes shipped alongside it, both measured to have ~0 effect on
    returns (correctness fixes, not performance levers): the HMM
    posture mapping could never reach `risk_off` with only 2 visited
    states (a 0..(n-1) empirical scale tied with `neutral`'s target
    score; rescaled to 0..2), and `optimization.covariance` gained
    `ledoit_wolf_corr` (shrink the correlation matrix, not raw
    covariance, so a near-zero-vol asset like BIL doesn't get
    shrunk toward the universe's average variance) -- adopted as the
    new default on this measurement. `config.yaml`'s `anomaly` block
    also had its `epochs`/`patience`/`refit_frequency_days` quietly
    diverged from what notebooks 09/11 actually validated (overridden
    locally, never written back); it is now the single source both
    read.

**Combined Tier-1 result: Sharpe 0.7382, essentially unchanged from
before any of these three fixes, and identical to plain GMV.** A
direct gate census with the fixed pipeline (16 sampled OOS weeks)
confirms why: **GMV still wins the utility gate 16/16 times.** Cash
is no longer degenerately attractive (its weight inside the max-Sharpe
book now ranges ~1-20% instead of being pinned to the cap), but the
max-Sharpe book's return advantage still doesn't overcome its higher
variance under the gate's quadratic risk-aversion penalty (A=5).
DIAGNOSTIC.md's own diagnosis anticipated this exactly: *"the gate is
not a safety net on the optimizer -- it is a second, stricter
optimizer that always prefers minimum variance... you have two
conflicting objective functions in series, and the second one wins
every time."* Tier 1 was worth doing on its own merits (V3 is a real,
measured negative contributor; cash is now priced correctly rather
than by mathematical accident), but it was **not sufficient** to move
the headline number -- the utility gate itself is the confirmed
bottleneck, and re-scoping it (DIAGNOSTIC.md Tier 2) is the next,
not-yet-applied step.

**Combined Tier-2 result: Sharpe rose from 0.7382 to 0.9103, a large,
real improvement on the actual frozen pipeline** (excess-return Sharpe
0.6333) -- directionally consistent with notebook 11's ablation (0.83
-> 0.99) though not identical in magnitude, expected since the
ablation ran on a different, shorter/differently-scoped date range and
without the anomaly override / turnover-cap interactions the full
frozen pipeline has. `black_litterman (frozen)` now beats every
classical benchmark in the comparison except `permanent` -- the first
time in this project's history the BL pipeline has cleared that bar.
The cost is real, not free: annualized vol nearly tripled (4.5% ->
14.4%) and max drawdown widened past `permanent`'s (-16.4% vs -12.6%),
because the recalibrated gate now lets the higher-vol max-Sharpe book
win the large majority of weeks instead of defaulting to minimum
variance.

**The bucket-level allocation layer does NOT reproduce DIAGNOSTIC.md's
own counterfactual, and this is reported as measured rather than
reframed.** DIAGNOSTIC.md §5.3 found an isolated bucket-level
counterfactual at Sharpe 1.279 OOS, beating `permanent` (1.067) in
that window. Once actually built and wired into this repo's real
pipeline (`strategy.bucket_black_litterman_strategy`, with the real
gate, real risk-free rate, and real turnover cap), it scores **0.8602**
-- close to `risk_parity` and `hrp`, but behind both the asset-level
book (0.9103) and `permanent` (1.0841). The most likely explanation is
that DIAGNOSTIC.md's counterfactual was computed as an isolated
experiment whose rf handling, gate behavior, and turnover/anomaly
interactions were not necessarily identical to the full pipeline this
repo now runs, so the two numbers are not measuring quite the same
object despite the shared label. Kept in the codebase behind
`modules.bucket_level` for future comparison, not deleted, per this
project's discipline of reporting negative or unremarkable results
plainly.

**Permanent still leads the whole comparison (1.0841 Sharpe), the same
conclusion as every prior stage of this project.** Tier 2's real,
measured win is that the BL pipeline's own OOS Sharpe now clears every
classical benchmark it previously lost to except `permanent` itself --
achieved by fixing the gate's calibration, not any signal or view
logic, and consistent with DIAGNOSTIC.md §3's diagnosis that the gate
was the dominant bottleneck. It is not yet a result that beats the
benchmark this project is measured against.

**Combined Tier-3 result: essentially flat on the strategy's own
number, and a modestly fairer (harder) benchmark.**
`black_litterman (frozen)` moved from 0.9103 to **0.9029** -- within
noise of Tier 2's number, not a real change. `permanent`, by contrast,
moved from 1.0841 to **1.0571**: capping its `cash` bucket (BIL alone,
previously an uncapped 25%) to the same 20% limit the strategy already
respects pulled its Sharpe down measurably, since `cash` had been
riding an advantage no other book in the comparison had. `black_
litterman (bucket-level)` also moved (0.8602 -> 0.8070), driven by the
new `n_states=4` regime read (bucket-level V1 is still active) rather
than V2 (bucket-level has no V2 view at all). `gmv`, `risk_parity`,
`hrp`, and `max_sharpe_static` are unchanged -- none of them touch V2,
HMM `n_states`, or a capped `permanent`/`sixty_forty` call.
`sixty_forty`'s Sharpe is also unchanged despite now being capped too:
nothing in its equity/fixed_income split actually exceeded 20% in this
universe, so the cap only ever bound for `permanent`'s single-ticker
`cash` bucket. None of Tier 3's three items moved the headline number
the way Tier 2's gate recalibration did, and that absence is itself
informative: this pipeline's remaining, measurable headroom was in the
gate's calibration, not in the HMM's state count, V2's asset coverage,
or the benchmark's fairness (though the last of those was still worth
fixing on its own terms -- an uncapped benchmark was never a fair
comparison to begin with, regardless of how much it moved the number).

**Momentum (V5) result: a real, measured regression -- Sharpe fell
from 0.9029 to 0.7172 (excess Sharpe 0.6319 -> 0.4357; ann. return
12.96% -> 9.57%).** This does not match ANALYSIS_V2.md's own
standalone momentum harness, which found cross-sectional momentum
raising IS and OOS returns and the absolute-trend leg cutting
drawdown -- but that harness tested momentum in isolation (a naive
tilt on top of `permanent`, no Black-Litterman fusion, no utility
gate), not wired into the actual pipeline this repo runs. This is the
same shape of surprise the bucket-level layer produced (ANALYSIS_V2.md
§3): a signal that looks good standalone can behave differently once
it flows through BL fusion and a utility gate that reacts to the
resulting `mu_BL`, not just to the raw signal. `black_litterman
(frozen)` no longer beats every classical benchmark the way it did
after Tier 2/3 -- it now trails `risk_parity`, `hrp`, and even the
bucket-level book, though it still beats `gmv`, `max_sharpe_static`,
and `sixty_forty`. `modules.momentum_view` stays `true` for now: this
one frozen-pipeline reading is a real, honest data point, but the
project's own convention (matching how V3 was disabled) is to make
that call from the stage-11 ablation's formal marginal-contribution
number, not from a single before/after comparison -- that ablation
re-run, with excess Sharpe as the primary metric, is the next step.

**Momentum (V5) ablation result and final disposition: -0.236 excess
Sharpe, the largest negative marginal contribution ever measured in
this study, larger in relative terms than V3's original -0.265.**
Modernizing the stage-11 ablation harness first (it had never been
updated for `rf_series`, `meanrev_eligible`, or the BIC-selected HMM
`n_states` -- it was measuring a stale, pre-Tier-1 pipeline) also
reconfirmed the rest of the module picture on the current, correct
pipeline: V1 remains the clearest positive contributor (+0.081 excess
Sharpe); V2 stays ~neutral (-0.003); V3 and V4 are now structural
no-ops (V3 already disabled, V4 never wired into the backtest); the
anomaly override never fired at all in this exact OOS window. On V5's
measurement, `modules.momentum_view` was set `false` -- the same
measured-negative -> disabled treatment V3 got in Tier 1, applied
consistently rather than as a special case. Re-running the frozen OOS
walk-forward with momentum off recovers (and modestly exceeds, mostly
via ordinary calendar drift between runs) Tier 3's pre-momentum
number: **Sharpe 0.9491, excess Sharpe 0.6784** -- `black_litterman
(frozen)` again clears every classical benchmark except `permanent`.
Momentum's implementation, tests, and full negative result -- both
the frozen-pipeline reading and the formal ablation number -- all stay
in the codebase, unedited: a signal that was implemented, honestly
tried, and rejected on measured evidence is exactly the kind of result
this project's methodology exists to produce.

### The benchmark comparison itself is window-dependent

**Historical (2026-11-01): this subsection describes the pre-ANALYSIS_V4
pipeline** (the Black-Litterman units bug, Sec above) and is kept for
the record, not deleted -- the current, corrected config does not
reduce to plain GMV. See "ANALYSIS_V4: the corrected numbers" above
for the live story.

Re-running `permanent` and GMV over the **in-sample** period
(2013-2021, never used to design either) reframes the entire question
(DIAGNOSTIC.md §5.3):

| Strategy | 2013-2021 (IS) | 2022-2026 (OOS) |
| --- | --- | --- |
| permanent | **0.476** | 1.067 |
| GMV (= what ATLAS currently is) | **1.018** | 0.734 |

Permanent's OOS lead is not a stable property of the benchmark -- it
is a property of *this specific window* (a commodity spike, ~5% cash
yields, and an equity bull market all landed in 2022-2026). Over
2013-2021, the minimum-variance posture ATLAS has converged to scored
*better* than Permanent, 1.018 vs. 0.476. Neither number should be
read as "the" answer; judged against a single lucky or unlucky draw,
either strategy can look definitively better. This does not excuse
the utility-gate finding above, but it means the honest headline is
"ATLAS currently behaves like a minimum-variance book, which wins in
some regimes and loses in others" rather than "ATLAS loses to
Permanent."

Grid-searching mean-reversion parameters IS-only, selected for
cross-fold stability, remains in place (`meanreversion.lookback_days=20`);
turnover parameters are no longer grid-selected -- see `config.yaml`'s
`rebalance` section and notebook 09's addenda for the full history and
every intermediate number.

**On statistical significance (corrected 2026-11-01):** the simple
`0.5/√years` convention used in earlier drafts of this section
understated the true sampling noise. The asymptotic standard error of
a Sharpe ratio estimate is `sqrt((1 + SR^2/2) / years)`
(docs/RESELECTION.md Sec 7) -- for a Sharpe near 1.0 over ~4.8 years
of OOS data that is **roughly ±0.5**, more than double the ±0.22
figure this section originally stated. This table should be read as a
set of plausible outcomes clustered around a similar Sharpe, not a
confident ranking -- more so than previously stated. Full per-quarter
breakdown and methodology notes in
`notebooks/09_strategy_backtest.ipynb`; the full evidence-based
diagnosis is in `DIAGNOSTIC.md`.

**Stage 10 forward-looking risk report** (notebook 10) -- **historical
(2026-11-01): run on the pre-ANALYSIS_V4 pipeline, kept for the
record, not re-run**. On the current book as of 2026-07-24: historical
stress through 2008/2020/2022 shows
-17.6% / -16.9% / -10.4% cumulative return respectively (GFC 2008 the
worst, -22.6% max drawdown); a reverse stress scan of the full
2007-2026 history independently rediscovers the COVID crash
(2020-03-16, -4.8%) as the single worst realized day, cross-validating
the hand-picked scenario windows. A 1,000-path GBM Monte Carlo on the
strategy's own realized OOS drift/vol (4.4% / 5.3%) gives P(positive)
of 80% at 1 year rising to 95% at 4 years.

**Stage 11 ablation study** (notebook 11), the project's designated
referee for module worth: V1 (regime view) is the strategy's clearest
positive contributor (+0.147 marginal OOS Sharpe); V3 (technical view)
is actively hurting performance (-0.265 marginal Sharpe, the largest
effect in the study, in the wrong direction); V2 (mean-reversion) is
essentially inert (-0.013), consistent with a diagnosed unit-scale bug
(since fixed, see above); the anomaly override barely moves the needle (+0.002,
matching stage 4's original finding); sentiment (V4) is a structural
zero since it was never wired into the backtested pipeline. A
turnover-cap sensitivity check found relaxing the frozen 1% cap to the
S4-convention 2% raises OOS Sharpe from 0.806 to 0.875 with no
drawdown cost -- see below for the resulting config changes.

**This ablation was re-run on the current pipeline for stage-11 Step 2
(ANALYSIS_V2.md), ranked primarily by excess Sharpe.** V1 is still the
clearest positive contributor (+0.081 excess Sharpe); V2 still ~zero
(-0.003); V3/V4 are now structural no-ops (V3 already disabled since
Tier 1, V4 never wired in); the anomaly override never fired in this
exact window; and V5 (momentum, added and measured for the first time
here) came back at **-0.236 excess Sharpe, the largest negative
marginal contribution of any module measured across this whole
study** -- see the Results section above for the full writeup and the
resulting `modules.momentum_view: false`.

## License

[MIT](LICENSE)
