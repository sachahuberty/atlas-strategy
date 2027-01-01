"""Canonical results build (deliverables task, Phase 1).

One place that runs the CURRENT config's strategy (V2 and anomaly ON,
exactly what trades live -- the same construction `live.build_strategy`
uses) plus the six classical benchmarks (permanent, 60/40, static max
Sharpe, GMV, risk parity, HRP -- ported from notebook 09's own
benchmark cell, not duplicated ad hoc a second time), on ONE fixed
data snapshot, and reduces the results into the tables `scripts/
build_results.py` writes to `reports/results/`. This module contains
no strategy logic of its own: every allocation/view/gate decision is
delegated to `allocation.py`/`strategy.py`/`views.py`/`live.py`
exactly as already tested there. It only runs them and reports.

Public API:
    SNAPSHOT_DATE                            # 2026-10-22, the fixed
                                              # data snapshot date
    DataSnapshot                             # dataclass
    load_snapshot(cfg, snapshot_date=SNAPSHOT_DATE) -> DataSnapshot
    benchmark_strategies(cfg, class_bucket, returns, is_end)
        -> dict[str, StrategyFn]
    current_strategy_with_logs(cfg, posture_cfg, class_bucket,
        rf_series, meanrev_eligible) -> (StrategyFn, dict, dict)
    weekly_returns(daily_returns) -> pd.Series
    window_metrics(daily_returns, rf_series, start, end,
        n_trials=None, sharpe_std_across_trials=None) -> dict
    paired_test(returns_a, returns_b, start, end) -> dict
    weights_history_df(result) -> pd.DataFrame
    turnover_history_df(result) -> pd.DataFrame
    regime_timeline_df(bl_log, anomaly_log) -> pd.DataFrame
    gate_census_df(bl_log) -> pd.DataFrame
    class_exposure_df(weights_df, class_bucket) -> pd.DataFrame
    build_summary(results, rf_series, windows, n_trials=171,
        sharpe_std_across_trials=None, provenance=None) -> dict
    ablation_table(cfg, snapshot, posture_cfg, meanrev_eligible,
        windows, baseline_result=None) -> pd.DataFrame
    live_summary(history_path=None) -> dict
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import pandas as pd

from . import allocation, backtest, data, live, metrics, universe

StrategyFn = Callable[[pd.Timestamp, pd.DataFrame], pd.Series]

SNAPSHOT_DATE = pd.Timestamp("2026-10-22")

ABLATION_MODULES = (
    "regime_view",
    "meanreversion_view",
    "technical_view",
    "momentum_view",
    "anomaly_override",
)


# --------------------------------------------------------------------- #
# Data snapshot
# --------------------------------------------------------------------- #
@dataclass
class DataSnapshot:
    """Prices/returns/rf, all truncated to the SAME fixed `as_of`
    (never 'today') -- so every number this module produces is
    reproducible from the same inputs regardless of when the build
    actually runs."""

    prices: pd.DataFrame
    returns: pd.DataFrame
    rf_series: pd.Series
    class_bucket: pd.Series
    tickers: list[str]
    snapshot_date: pd.Timestamp
    price_cache_file: str
    macro_cache_file: str


def _find_cached(prefix: str, key: str, min_date: pd.Timestamp):
    """The oldest existing `data/raw/{prefix}_{key}_*.parquet` whose
    data already extends through `min_date` -- oldest first so a
    stable, already-used cache is preferred over whatever is freshest,
    and nothing is re-downloaded just because a newer cache exists."""
    candidates = sorted(data.RAW_DIR.glob(f"{prefix}_{key}_*.parquet"))
    for path in candidates:
        df = pd.read_parquet(path)
        if len(df.index) and df.index.max() >= min_date:
            return path, df
    return None


def load_snapshot(
    cfg: dict, snapshot_date: pd.Timestamp = SNAPSHOT_DATE
) -> DataSnapshot:
    """Load the universe + prices + DTB3, truncated to `snapshot_date`.

    Reuses an existing `data/raw/` cache file if one already covers
    `snapshot_date` (the common case: this project downloads prices
    through "latest" on every live run, so a cache from any day on or
    after `snapshot_date` already has what's needed) -- downloads once
    via `data.download_prices`/`download_macro` only if none does.
    Either way, everything after loading is truncated to
    `.loc[:snapshot_date]`, so the result is identical regardless of
    which cache happened to satisfy it.
    """
    as_of_universe = pd.Timestamp(cfg["general"]["is_end_date"])
    universe_df = universe.load_universe(as_of_universe)
    tickers = universe_df.index.tolist()
    class_bucket = universe_df["class_bucket"]

    start_date = cfg["general"]["start_date"]
    price_key = f"{'-'.join(sorted(tickers))}_{start_date}_latest"
    found = _find_cached("prices", price_key, snapshot_date)
    if found is None:
        prices_full = data.download_prices(tickers, start=start_date)
        found = _find_cached("prices", price_key, snapshot_date)
        price_cache_file = found[0].name if found else "freshly downloaded"
    else:
        price_path, prices_full = found
        price_cache_file = price_path.name

    prices = data.align_calendars(prices_full).loc[:snapshot_date]
    returns = data.daily_returns(prices)

    fred_series = cfg["risk_free"]["fred_series"]
    macro_key = f"{fred_series}_{start_date}_latest"
    found_macro = _find_cached("macro", macro_key, snapshot_date)
    if found_macro is None:
        rf_raw_full = data.download_macro([fred_series], start=start_date)
        found_macro = _find_cached("macro", macro_key, snapshot_date)
        macro_cache_file = (
            found_macro[0].name if found_macro else "freshly downloaded"
        )
    else:
        macro_path, rf_raw_full = found_macro
        macro_cache_file = macro_path.name

    rf_series = (
        (rf_raw_full[fred_series] / 100.0).reindex(returns.index).ffill()
    )

    return DataSnapshot(
        prices=prices,
        returns=returns,
        rf_series=rf_series,
        class_bucket=class_bucket,
        tickers=tickers,
        snapshot_date=snapshot_date,
        price_cache_file=price_cache_file,
        macro_cache_file=macro_cache_file,
    )


# --------------------------------------------------------------------- #
# Strategies: current (live) + benchmarks
# --------------------------------------------------------------------- #
def current_strategy_with_logs(
    cfg: dict,
    posture_cfg: dict,
    class_bucket: pd.Series,
    rf_series: pd.Series,
    meanrev_eligible: pd.Index,
) -> tuple[StrategyFn, dict, dict]:
    """The exact strategy `live.build_strategy` constructs (Black-
    Litterman + anomaly override, gated on `cfg["modules"]
    ["anomaly_override"]`), wrapped so every weekly decision's
    diagnostics land in two DATE-KEYED dicts (`bl_log`, `anomaly_log`)
    instead of the single overwrite-each-call dict `live.py` uses for
    its one-decision-per-process live runner. `backtest.run` calls the
    strategy many times in one process, so this is the only change
    needed to get a per-date regime/gate/anomaly timeline out of a
    single `backtest.run` call -- nothing in `live.py`/`strategy.py`
    is modified.
    """
    bl_log: dict[pd.Timestamp, dict] = {}
    anomaly_log: dict[pd.Timestamp, dict] = {}
    ctx = {"as_of": None}

    def bl_record(diag: dict) -> None:
        bl_log[ctx["as_of"]] = diag

    def anomaly_record(diag: dict) -> None:
        anomaly_log[ctx["as_of"]] = diag

    inner = live.build_strategy(
        cfg, posture_cfg, class_bucket, rf_series, meanrev_eligible,
        bl_record=bl_record, anomaly_record=anomaly_record,
    )

    def strategy_fn(as_of: pd.Timestamp, window: pd.DataFrame) -> pd.Series:
        ctx["as_of"] = as_of
        return inner(as_of, window)

    return strategy_fn, bl_log, anomaly_log


def benchmark_strategies(
    cfg: dict,
    class_bucket: pd.Series,
    returns: pd.DataFrame,
    is_end: pd.Timestamp,
) -> dict[str, StrategyFn]:
    """The six classical benchmarks, ported verbatim from notebook
    09's own benchmark cell (not re-derived): `permanent`/`sixty_forty`
    capped at the strategy's own per-asset cap; `max_sharpe_static`
    fit ONCE on the IS snapshot's trailing `lookback_days` window and
    held forever after; `gmv`/`risk_parity`/`hrp` refit every week on
    a rolling `lookback_days` window, same as the strategy's own
    covariance estimation.
    """
    acfg = cfg["optimization"]
    lookback = acfg["lookback_days"]
    cov_method = acfg["covariance"]
    cap = cfg["constraints"]["per_asset_cap"]

    snapshot_window = returns.loc[:is_end].tail(lookback)
    mu_is = allocation.mean_returns(snapshot_window)
    cov_is = allocation.covariance_matrix(snapshot_window, method=cov_method)
    w_max_sharpe_static = allocation.max_sharpe(mu_is, cov_is, cfg)

    def _classical(method: str) -> StrategyFn:
        def strategy_fn(
            as_of: pd.Timestamp, window: pd.DataFrame
        ) -> pd.Series:
            w = window.tail(lookback)
            cov_t = allocation.covariance_matrix(w, method=cov_method)
            if method == "gmv":
                return allocation.gmv(cov_t, cfg)
            if method == "risk_parity":
                return allocation.risk_parity(cov_t, cfg)
            if method == "hrp":
                return allocation.hrp(w, cfg)
            raise ValueError(method)

        return strategy_fn

    def permanent_fn(as_of: pd.Timestamp, window: pd.DataFrame) -> pd.Series:
        return allocation.permanent(class_bucket, cap=cap)

    def sixty_forty_fn(as_of: pd.Timestamp, window: pd.DataFrame) -> pd.Series:
        return allocation.sixty_forty(class_bucket, cap=cap)

    def max_sharpe_static_fn(
        as_of: pd.Timestamp, window: pd.DataFrame
    ) -> pd.Series:
        return w_max_sharpe_static

    return {
        "permanent": permanent_fn,
        "sixty_forty": sixty_forty_fn,
        "max_sharpe_static": max_sharpe_static_fn,
        "gmv": _classical("gmv"),
        "risk_parity": _classical("risk_parity"),
        "hrp": _classical("hrp"),
    }


def weekly_curves_df(
    results: dict[str, backtest.BacktestResult], start: str
) -> pd.DataFrame:
    """Growth of 1 from `start`, net of costs, at each week's last close
    (one column per strategy), starting with a row of ones."""
    daily = pd.DataFrame({k: r.daily_returns for k, r in results.items()})
    before = daily.index[daily.index < pd.Timestamp(start)]
    nav = (1.0 + daily.loc[start:]).cumprod()
    weekly = nav.loc[sorted(backtest.week_end_dates(nav.index))]
    base = before[-1] if len(before) else nav.index[0]
    first = pd.DataFrame(1.0, index=[base], columns=nav.columns)
    out = pd.concat([first, weekly])
    out.index.name = "date"
    return out


# --------------------------------------------------------------------- #
# Metrics by window
# --------------------------------------------------------------------- #
def weekly_returns(daily_returns: pd.Series) -> pd.Series:
    """Weekly returns from a daily series via the week-end NAV ratio
    (same formula as `scripts/reselection_phase4_stats.py`'s
    `_weekly_returns`, kept as a separate small implementation here
    rather than importing a one-off historical script into the
    reusable reporting path)."""
    weeks = sorted(backtest.week_end_dates(daily_returns.index))
    nav = (1.0 + daily_returns).cumprod()
    nav_at_weeks = nav.reindex(weeks)
    weekly = nav_at_weeks.pct_change()
    if len(weekly):
        weekly.iloc[0] = nav_at_weeks.iloc[0] - 1.0
    return weekly


def window_metrics(
    daily_returns: pd.Series,
    rf_series: pd.Series,
    start: str | pd.Timestamp,
    end: str | pd.Timestamp,
    n_trials: int | None = None,
    sharpe_std_across_trials: float | None = None,
) -> dict:
    """Every per-window statistic the deliverables task asks for, on
    the daily-return slice `[start, end]`: ann return/vol, excess
    Sharpe (vs `rf_series`), its asymptotic SE (`sqrt((1+SR^2/2)/
    years)`), Sortino, max drawdown, Calmar, hit rate. If `n_trials`
    is given, also the current config's deflated/probabilistic Sharpe
    (weekly units) -- omitted (None) otherwise, since a benchmark's
    Sharpe was never selected from a multiple-comparisons search and
    deflating it would misrepresent what DSR corrects for.
    """
    window = daily_returns.loc[start:end]
    aligned_rf = rf_series.reindex(window.index)
    span_days = (
        (window.index.max() - window.index.min()).days if len(window) else 0
    )
    years = span_days / 365.25 if span_days else 0.0
    excess_sharpe = (
        metrics.sharpe(window, rf=aligned_rf) if len(window) else 0.0
    )
    rf_mean = float(aligned_rf.mean()) if len(aligned_rf) else 0.0

    out = {
        "ann_return": metrics.ann_return(window),
        "ann_vol": metrics.ann_vol(window),
        "excess_sharpe": excess_sharpe,
        "sharpe_se": (
            metrics.sharpe_standard_error(excess_sharpe, years)
            if years > 0
            else None
        ),
        "sortino": metrics.sortino(window, rf=rf_mean),
        "max_drawdown": metrics.max_drawdown(window),
        "calmar": metrics.calmar(window),
        "hit_rate": metrics.hit_rate(window),
        "years": years,
        "n_days": len(window),
    }

    if n_trials is not None and len(window):
        weekly = weekly_returns(window)
        n_weeks = len(weekly.dropna())
        out["n_weeks"] = n_weeks
        if n_weeks > 1:
            out["deflated_sharpe_ratio_weekly"] = (
                metrics.deflated_sharpe_ratio(
                    excess_sharpe, n_trials=n_trials, n_obs=n_weeks,
                    periods_per_year=52,
                    sharpe_std_across_trials=sharpe_std_across_trials,
                )
            )
            out["probabilistic_sharpe_ratio_weekly_no_trial_correction"] = (
                metrics.deflated_sharpe_ratio(
                    excess_sharpe, n_trials=1, n_obs=n_weeks,
                    periods_per_year=52,
                )
            )
    return out


def paired_test(
    returns_a: pd.Series,
    returns_b: pd.Series,
    start: str | pd.Timestamp,
    end: str | pd.Timestamp,
) -> dict:
    """Newey-West HAC test of the weekly return DIFFERENCE (a - b)
    over `[start, end]` -- the paired significance test the task asks
    for between ATLAS and Permanent."""
    weekly_a = weekly_returns(returns_a.loc[start:end])
    weekly_b = weekly_returns(returns_b.loc[start:end])
    common = weekly_a.index.intersection(weekly_b.index)
    diff = (weekly_a.loc[common] - weekly_b.loc[common]).dropna()
    return metrics.newey_west_mean_test(diff)


# --------------------------------------------------------------------- #
# Tables: weights / turnover / regime timeline / gate census / class exposure
# --------------------------------------------------------------------- #
def weights_history_df(result: backtest.BacktestResult) -> pd.DataFrame:
    return result.weights.copy()


def turnover_history_df(result: backtest.BacktestResult) -> pd.DataFrame:
    df = result.turnover.rename("turnover").to_frame()
    df["cost"] = result.costs.reindex(df.index)
    return df


def regime_timeline_df(
    bl_log: dict[pd.Timestamp, dict], anomaly_log: dict[pd.Timestamp, dict]
) -> pd.DataFrame:
    """One row per decision date: regime posture, the gate's selected
    book and utility margin, and the anomaly override's active/fired
    state that same week."""
    rows = []
    for as_of in sorted(bl_log):
        bl = bl_log[as_of]
        anomaly = anomaly_log.get(as_of, {})
        rows.append(
            {
                "as_of": as_of,
                "posture": bl.get("regime", {}).get("posture"),
                "gate_selected": bl.get("gate", {}).get("selected"),
                "utility_margin": bl.get("gate", {}).get("utility_margin"),
                "anomaly_active": anomaly.get("active", False),
                "anomaly_fired": anomaly.get("fired", False),
                "anomaly_recon_error": anomaly.get("recon_error"),
                "anomaly_threshold": anomaly.get("threshold"),
            }
        )
    return pd.DataFrame(rows).set_index("as_of")


def gate_census_df(bl_log: dict[pd.Timestamp, dict]) -> pd.DataFrame:
    """How often each candidate book won the utility gate, counts and
    fraction of decisions."""
    selected = [
        diag.get("gate", {}).get("selected") for diag in bl_log.values()
    ]
    counts = pd.Series(selected).value_counts()
    out = counts.rename("count").to_frame()
    out["fraction"] = out["count"] / out["count"].sum()
    return out


def class_exposure_df(
    weights_df: pd.DataFrame, class_bucket: pd.Series
) -> pd.DataFrame:
    """Daily weight by asset class: sums `weights_df`'s columns
    grouped by `class_bucket`, one row per date."""
    aligned_classes = class_bucket.reindex(weights_df.columns)
    return weights_df.T.groupby(aligned_classes).sum().T


# --------------------------------------------------------------------- #
# summary.json assembly
# --------------------------------------------------------------------- #
def build_summary(
    results: dict[str, backtest.BacktestResult],
    rf_series: pd.Series,
    windows: dict[str, tuple[str, str]],
    atlas_key: str = "atlas",
    benchmark_key: str = "permanent",
    n_trials: int = 171,
    sharpe_std_across_trials: float | None = None,
    provenance: dict | None = None,
) -> dict:
    """Per-window metrics for every strategy in `results`, plus the
    paired Newey-West test of `atlas_key` vs `benchmark_key`, plus
    `atlas_key`'s deflated/probabilistic Sharpe (weekly, `n_trials`)
    each window. `windows` maps a window name to an (start, end) pair
    of date strings; order is preserved in the output."""
    out: dict = {"windows": {}}
    for window_name, (start, end) in windows.items():
        window_out: dict = {}
        for name, result in results.items():
            m = window_metrics(
                result.daily_returns, rf_series, start, end,
                n_trials=n_trials if name == atlas_key else None,
                sharpe_std_across_trials=sharpe_std_across_trials,
            )
            m["avg_weekly_turnover"] = (
                float(result.turnover.loc[start:end].mean())
                if len(result.turnover.loc[start:end])
                else 0.0
            )
            m["cost_drag"] = float(result.costs.loc[start:end].sum())
            window_out[name] = m
        if atlas_key in results and benchmark_key in results:
            window_out["paired_atlas_vs_" + benchmark_key] = paired_test(
                results[atlas_key].daily_returns,
                results[benchmark_key].daily_returns,
                start, end,
            )
        out["windows"][window_name] = window_out
    out["n_trials"] = n_trials
    out["sharpe_std_across_trials"] = sharpe_std_across_trials
    if provenance:
        out.update(provenance)
    return out


# --------------------------------------------------------------------- #
# Ablation (informational only)
# --------------------------------------------------------------------- #
def ablation_table(
    cfg: dict,
    snapshot: DataSnapshot,
    posture_cfg: dict,
    meanrev_eligible: pd.Index,
    windows: dict[str, tuple[str, str]],
    baseline_result: backtest.BacktestResult | None = None,
) -> pd.DataFrame:
    """The module ablation re-run on the CORRECTED (current) pipeline,
    one module turned off at a time, reported by window. Informational
    only -- nothing here selects or changes any config value; see
    `docs/RESELECTION.md` for the pre-registered process that governs
    actual setting changes.
    """
    if baseline_result is None:
        baseline_fn, _, _ = current_strategy_with_logs(
            cfg, posture_cfg, snapshot.class_bucket, snapshot.rf_series,
            meanrev_eligible,
        )
        baseline_result = backtest.run(baseline_fn, snapshot.returns, cfg)

    rows = []
    for module in ABLATION_MODULES:
        currently_on = bool(cfg["modules"].get(module, False))
        variant_cfg = copy.deepcopy(cfg)
        variant_cfg["modules"][module] = False
        variant_fn, _, _ = current_strategy_with_logs(
            variant_cfg, posture_cfg, snapshot.class_bucket,
            snapshot.rf_series, meanrev_eligible,
        )
        variant_result = backtest.run(
            variant_fn, snapshot.returns, variant_cfg
        )

        for window_name, (start, end) in windows.items():
            base_m = window_metrics(
                baseline_result.daily_returns, snapshot.rf_series, start, end
            )
            variant_m = window_metrics(
                variant_result.daily_returns, snapshot.rf_series, start, end
            )
            rows.append(
                {
                    "module": module,
                    "currently_on": currently_on,
                    "structural_no_op": not currently_on,
                    "window": window_name,
                    "baseline_excess_sharpe": base_m["excess_sharpe"],
                    "variant_excess_sharpe": variant_m["excess_sharpe"],
                    "delta_excess_sharpe": (
                        variant_m["excess_sharpe"] - base_m["excess_sharpe"]
                    ),
                }
            )

    df = pd.DataFrame(rows)
    window_order = list(windows.keys())
    df["window"] = pd.Categorical(
        df["window"], categories=window_order, ordered=True
    )
    return df.sort_values(["window", "module"]).reset_index(drop=True)


# --------------------------------------------------------------------- #
# Live record (from live/history.csv -- never a backtest)
# --------------------------------------------------------------------- #
def live_summary(history_path: str | Path | None = None) -> dict:
    """Summarize `live/history.csv`: weeks decided, cumulative net
    return, cumulative Permanent return over the same weeks, and a
    per-week table. Entirely separate from every backtest number --
    this is the live period itself, read verbatim from the committed
    record, never recomputed."""
    default_path = data.PROJECT_ROOT / "live" / "history.csv"
    path = Path(history_path) if history_path else default_path
    df = pd.read_csv(path, parse_dates=["as_of"])
    decided = df[df["status"] == "ok"].copy()

    net = decided["book_return_net"].fillna(0.0)
    perm = decided["permanent_return"].fillna(0.0)
    cum_net = float((1.0 + net).prod() - 1.0)
    cum_perm = float((1.0 + perm).prod() - 1.0)

    weekly_table = decided[
        [
            "as_of", "status", "one_way_wanted", "one_way_executed",
            "cap_binding", "book_return_net", "permanent_return",
        ]
    ].copy()
    weekly_table["as_of"] = weekly_table["as_of"].dt.date.astype(str)

    return {
        "n_weeks": int(len(df)),
        "n_weeks_decided": int(len(decided)),
        "cumulative_book_return_net": cum_net,
        "cumulative_permanent_return": cum_perm,
        "weekly": weekly_table.to_dict(orient="records"),
    }
