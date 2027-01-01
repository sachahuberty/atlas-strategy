"""Step 2 in-sample selection (docs/STEP2_PREREG.md).

Evaluates the 16 pre-registered candidates on data through 2021-12-31
and applies the pre-registered rule. Refuses to read later data. Writes
`reports/results/step2_grid.csv`, `step2_folds.csv` and
`step2_decision.json`. About 5 minutes on 4 cores.

    python scripts/step2_select.py
"""
from __future__ import annotations

import copy
import itertools
import json
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from atlas import (
    allocation, backtest, data, live, meanreversion, overlays, reporting,
    reselection, selection, strategy,
)

REPORT_START = pd.Timestamp("2014-01-01")
MAX_DRAWDOWN = -0.20
STABILITY_MARGIN = 0.10
MIN_FOLD_WINS = 5
SIMPLICITY_MARGIN = 0.05
WIDE_TURNOVER_CAP = 0.10
LEVERS = ("sixty_forty_proxy", "trend", "vol_target", "turnover_10")


def load():
    cfg = data.load_config()
    posture_cfg = data.load_config(
        data.PROJECT_ROOT / "config" / "regime_posture.yaml"
    )
    snap = reporting.load_snapshot(cfg)
    is_end = pd.Timestamp(cfg["general"]["is_end_date"])
    prices = snap.prices.loc[:is_end]
    returns = snap.returns.loc[:is_end]
    eligible = meanreversion.hit_rate_eligible_tickers(prices, cfg)
    start = returns.index.searchsorted(REPORT_START)
    returns = returns.iloc[start - cfg["optimization"]["lookback_days"]:]
    reselection.assert_no_oos_access(returns, cfg)
    return (
        cfg, posture_cfg, returns, snap.rf_series.loc[:is_end],
        snap.class_bucket, eligible,
    )


def candidate_cfg(cfg: dict, levers: dict[str, bool]) -> dict:
    out = copy.deepcopy(cfg)
    if levers["sixty_forty_proxy"]:
        out["black_litterman"]["market_proxy"] = "sixty_forty"
    out["overlays"]["trend_filter"]["enabled"] = levers["trend"]
    out["overlays"]["vol_target"]["enabled"] = levers["vol_target"]
    if levers["turnover_10"]:
        out["rebalance"]["max_weekly_turnover"] = WIDE_TURNOVER_CAP
    return out


def _shared_chunk(dates):
    cfg, posture_cfg, returns, rf, buckets, eligible = load()
    cfg = copy.deepcopy(cfg)
    cfg["modules"]["anomaly_override"] = False
    return reselection.build_shared_caches(
        dates, returns, buckets, cfg, posture_cfg,
        cfg["regimes"]["market_ticker"], rf, eligible,
    )


def _anomaly_flags(dates):
    """The live override's own fired/not-fired sequence."""
    cfg, _, returns, _, _, _ = load()
    flags, sink = {}, {}
    base = pd.Series(1.0 / returns.shape[1], index=returns.columns)
    fn = strategy.with_anomaly_override(
        lambda as_of, window: base, cfg, record=sink.update
    )
    for as_of in dates:
        sink.clear()
        fn(as_of, returns.loc[:as_of])
        flags[as_of] = bool(sink.get("fired", False))
    return flags


def target_book(entry, flagged, cand_cfg, buckets):
    """One date's pre-overlay book: the same views, fusion, gate and
    anomaly blend as `live.build_strategy`, from the shared cache."""
    tickers = entry["tickers"]
    bcfg = cand_cfg["black_litterman"]
    prior = allocation.equilibrium_returns(
        strategy.market_proxy_weights(buckets, cand_cfg)
        .reindex(tickers).fillna(0.0),
        entry["cov"], entry["delta"],
    )
    fused = reselection.compute_variant_entry(
        {**entry, "prior": prior, "anomaly_flagged": False},
        buckets, cand_cfg, tickers,
    )
    fused["candidates"]["black_litterman"] = allocation.max_sharpe(
        fused["mu_bl"], entry["cov"], cand_cfg, rf=0.0,
        exclude=strategy.max_sharpe_exclusions(buckets, cand_cfg),
    )
    _, book = reselection.gate_select(
        fused, bcfg, bcfg["risk_aversion_for_utility_gate"]
    )
    if flagged:
        blend = cand_cfg["anomaly"]["blend_to_gmv"]
        book = (1 - blend) * book + blend * entry["gmv_weights"]
    return book


def _evaluate(args):
    levers, shared, flags = args
    cfg, _, returns, rf, buckets, _ = load()
    cand = candidate_cfg(cfg, levers)
    books = {
        d: target_book(e, flags[d], cand, buckets) for d, e in shared.items()
    }
    fn = overlays.with_risk_overlays(
        lambda as_of, window: books[as_of], cand, buckets
    )
    return levers, backtest.run(fn, returns, cand)


def summarize(result, rf, start, end):
    m = reporting.window_metrics(result.daily_returns, rf, start, end)
    m["avg_weekly_turnover"] = float(result.turnover.loc[start:end].mean())
    folds = {
        str(y): reporting.window_metrics(
            result.daily_returns, rf, f"{y}-01-01", f"{y}-12-31"
        )["excess_sharpe"]
        for y in range(start.year, end.year + 1)
    }
    return m, pd.Series(folds)


def decide(grid: pd.DataFrame, folds: pd.DataFrame, spy_sharpe, penalty):
    """Apply docs/STEP2_PREREG.md's selection rule."""
    base = "current"
    grid = grid.copy()
    grid["stability"] = [
        selection.stability_score(folds[n], penalty) for n in grid.index
    ]
    grid["fold_wins"] = [
        int((folds[n] > folds[base]).sum()) for n in grid.index
    ]
    grid["meets_drawdown"] = grid["max_drawdown"] >= MAX_DRAWDOWN
    grid["meets_goal"] = grid["meets_drawdown"] & (
        grid["excess_sharpe"] > spy_sharpe
    )
    grid["beats_current"] = (
        grid["stability"] >= grid.loc[base, "stability"] + STABILITY_MARGIN
    ) & (grid["fold_wins"] >= MIN_FOLD_WINS)

    def pick(pool):
        if pool.empty:
            return None
        near = pool[
            pool["excess_sharpe"]
            >= pool["excess_sharpe"].max() - SIMPLICITY_MARGIN
        ]
        return near.sort_values(
            ["n_changes", "excess_sharpe"], ascending=[True, False]
        ).index[0]

    winner = pick(grid[grid["meets_goal"] & grid["beats_current"]])
    fallback = pick(grid[grid["meets_drawdown"] & grid["beats_current"]])
    return grid, {
        "goal_met_in_sample": winner is not None,
        "selected": winner,
        "improvement_if_goal_not_met": None if winner else fallback,
        "spy_excess_sharpe": spy_sharpe,
    }


def main() -> None:
    cfg, _, returns, rf, buckets, _ = load()
    dates = sorted(backtest.week_end_dates(returns.index))
    with ProcessPoolExecutor(4) as pool:
        flag_job = pool.submit(_anomaly_flags, dates)
        chunks = list(pool.map(_shared_chunk, [dates[i::6] for i in range(6)]))
        flags = flag_job.result()
        shared = {d: e for c in chunks for d, e in c.items()}
        shared = {d: shared[d] for d in dates}
        combos = [
            dict(zip(LEVERS, v))
            for v in itertools.product([False, True], repeat=len(LEVERS))
        ]
        runs = list(
            pool.map(_evaluate, [(c, shared, flags) for c in combos])
        )

    end = returns.index[-1]
    rows, folds = {}, {}
    for levers, result in runs:
        name = "+".join(k for k in LEVERS if levers[k]) or "current"
        m, f = summarize(result, rf, REPORT_START, end)
        rows[name] = {**levers, "n_changes": sum(levers.values()), **m}
        folds[name] = f
    spy = pd.Series(0.0, index=returns.columns)
    spy["SPY"] = 1.0
    spy_m, folds["SPY"] = summarize(
        backtest.run(lambda a, w: spy, returns, cfg), rf, REPORT_START, end
    )
    folds = pd.DataFrame(folds)
    grid, decision = decide(
        pd.DataFrame(rows).T.infer_objects(), folds,
        spy_m["excess_sharpe"], cfg["grid_search"]["stability_penalty"],
    )
    decision["spy_max_drawdown"] = spy_m["max_drawdown"]
    decision["data_through"] = str(end.date())
    decision["config_hash"] = live._config_hash(cfg)
    out = data.PROJECT_ROOT / "reports" / "results"
    grid.to_csv(out / "step2_grid.csv", index_label="candidate")
    folds.to_csv(out / "step2_folds.csv", index_label="year")
    (out / "step2_decision.json").write_text(
        json.dumps(decision, indent=2) + "\n"
    )
    print(grid[["ann_return", "ann_vol", "excess_sharpe", "max_drawdown",
                "avg_weekly_turnover", "stability", "fold_wins",
                "meets_goal", "beats_current"]].round(3).to_string())
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
