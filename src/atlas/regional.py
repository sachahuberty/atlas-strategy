"""Atlas on other markets: same strategy and settings, local funds.

Runs the exact strategy `live.build_strategy` builds on a universe of
funds from another market, in that market's currency, and compares it
with the local stock index. Nothing is tuned here: `config/regional.yaml`
only lists the funds, the index and the data sources. The rules of the
test are in docs/REGIONAL_PROTOCOL.md.

Public API:
    load_regional_config(path) -> dict
    par_bond_returns(yields, years, annual_fee) -> pd.Series
    cash_returns(annual_rate, index) -> pd.Series
    fix_prices(prices, fixes) -> pd.DataFrame
    build_snapshot(market, prices, rate, jgb_yields, rcfg)
        -> reporting.DataSnapshot
    market_config(cfg, market) -> dict
    run_market(cfg, posture_cfg, market, snapshot)
        -> (dict[str, BacktestResult], dict)
    stress_costs(results, multiplier) -> dict[str, pd.Series]
    window_stats(daily_returns, rf_series, start, end) -> dict
    first_full_week(index, position) -> int
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd

from . import (
    backtest, data, meanreversion, metrics, overlays, reporting,
)

REGIONAL_CONFIG_PATH = data.PROJECT_ROOT / "config" / "regional.yaml"
JGB_PREFIX = "JGB"
CASH_TICKER = "CASH"


def load_regional_config(path: str | Path = REGIONAL_CONFIG_PATH) -> dict:
    """The markets, their funds and data sources."""
    return data.load_config(path)


def listed_tickers(market: dict) -> list[str]:
    """The market's funds that trade (not computed from rates)."""
    return [
        t for t in market["universe"]
        if t != CASH_TICKER and not t.startswith(JGB_PREFIX)
    ]


def par_bond_returns(
    yields: pd.Series, years: int, annual_fee: float = 0.0
) -> pd.Series:
    """Daily return of always holding a government bond of `years`.

    Each day the fund buys a bond priced at par at yesterday's yield
    (semi-annual coupons) and sells it at today's yield, a day or a
    weekend older.
    """
    y = yields.dropna()
    coupon = y.shift(1).to_numpy()
    elapsed = (y.index.to_series().diff().dt.days / 365.25).to_numpy()
    k = np.arange(1, 2 * years + 1)[:, None]
    discount = (1.0 + y.to_numpy() / 2.0) ** (-2.0 * (k / 2.0 - elapsed))
    price = (coupon / 2.0 * discount).sum(axis=0) + discount[-1]
    out = pd.Series(price - 1.0 - annual_fee * elapsed, index=y.index)
    return out.fillna(0.0)


def cash_returns(annual_rate: pd.Series, index: pd.DatetimeIndex) -> pd.Series:
    """Daily return of cash on `index`: the last known rate times the
    days since the previous trading day."""
    rate = annual_rate.reindex(index).shift(1).bfill()
    days = index.to_series().diff().dt.days.fillna(0.0)
    return rate * days / 365.0


def fix_prices(prices: pd.DataFrame, fixes: dict) -> pd.DataFrame:
    """Apply the documented corrections to known errors in the source."""
    out = prices.copy()
    for ticker, fix in (fixes or {}).items():
        if ticker not in out.columns:
            continue
        for day in fix.get("drop", []):
            if pd.Timestamp(day) in out.index:
                out.loc[pd.Timestamp(day), ticker] = np.nan
        for day, factor in fix.get("rescale", {}).items():
            out.loc[out.index < pd.Timestamp(day), ticker] *= factor
    return out


def build_snapshot(
    market: dict,
    prices: pd.DataFrame,
    rate: pd.Series,
    jgb_yields: pd.DataFrame | None,
    rcfg: dict,
) -> reporting.DataSnapshot:
    """Put one market's funds, computed bonds and cash on the calendar of
    its index, from the first day every fund exists.

    `rate` is the local short-term rate (annual, decimal), already
    lagged; `jgb_yields` has one column per maturity in years.
    """
    end = pd.Timestamp(rcfg["end_date"])
    tickers = list(market["universe"])
    listed = listed_tickers(market)
    calendar = prices[market["index_ticker"]].dropna().index
    clean = fix_prices(prices[listed], rcfg.get("price_fixes"))
    clean = clean.reindex(clean.index.union(calendar)).ffill().loc[calendar]

    columns = {t: clean[t] for t in listed}
    for t in tickers:
        if t.startswith(JGB_PREFIX):
            years = int(t[len(JGB_PREFIX):])
            r = par_bond_returns(
                jgb_yields[years], years, rcfg["jgb"]["annual_fee"]
            )
            level = (1.0 + r).cumprod()
            columns[t] = (
                level.reindex(level.index.union(calendar)).ffill()
                .loc[calendar]
            )
    rf = rate.reindex(rate.index.union(calendar)).ffill().loc[calendar]
    if CASH_TICKER in tickers:
        columns[CASH_TICKER] = (1.0 + cash_returns(rf, calendar)).cumprod()

    table = pd.DataFrame(columns)[tickers].loc[:end]
    first = max(table[t].first_valid_index() for t in tickers)
    table = table.loc[first:]
    return reporting.DataSnapshot(
        prices=table,
        returns=data.daily_returns(table),
        rf_series=rf.loc[table.index],
        class_bucket=pd.Series(market["universe"]).loc[tickers],
        tickers=tickers,
        snapshot_date=table.index[-1],
        price_cache_file="regional",
        macro_cache_file=market["risk_free"]["fred_series"],
    )


def market_config(cfg: dict, market: dict) -> dict:
    """The live config, with the local index as the stock market whose
    regime Atlas reads. No other setting changes."""
    out = copy.deepcopy(cfg)
    out["regimes"]["market_ticker"] = market["index_ticker"]
    return out


def first_full_week(index: pd.DatetimeIndex, position: int) -> int:
    """Position of the first day, at or after `position`, that opens a
    week of four trading days or more. The first decision then has a few
    days of prices: with a single one, no risk can be measured."""
    iso = index.isocalendar()
    week = iso["year"] * 100 + iso["week"]
    for i in range(position, len(index)):
        opens = i == 0 or week.iloc[i] != week.iloc[i - 1]
        if opens and (week.iloc[i:i + 7] == week.iloc[i]).sum() >= 4:
            return i
    raise ValueError("no full trading week left")


def run_market(
    cfg: dict,
    posture_cfg: dict,
    market: dict,
    snapshot: reporting.DataSnapshot,
) -> tuple[dict[str, backtest.BacktestResult], dict]:
    """Backtest Atlas with and without its trend filter, two fixed mixes
    and the local index, all with the same costs and weekly calendar.

    The one fitted choice Atlas makes from past prices once and for all
    (which funds tend to bounce back) uses prices before the test only.
    """
    mcfg = market_config(cfg, market)
    start = pd.Timestamp(market["report_start"])
    warm_up = mcfg["optimization"]["lookback_days"]
    first = snapshot.returns.index.searchsorted(start)
    begin = first_full_week(snapshot.returns.index, max(0, first - warm_up))
    returns = snapshot.returns.iloc[begin:]
    past = snapshot.prices.loc[snapshot.prices.index < start]
    eligible = meanreversion.hit_rate_eligible_tickers(past, mcfg)

    no_filter = copy.deepcopy(mcfg)
    no_filter["overlays"]["trend_filter"]["enabled"] = False
    base, bl_log, anomaly_log = reporting.current_strategy_with_logs(
        no_filter, posture_cfg, snapshot.class_bucket, snapshot.rf_series,
        eligible,
    )
    # The filter acts after the optimiser, so both versions share the
    # same (slow) weekly optimisation.
    base = backtest.memoize_strategy(base)
    strategies = {
        "atlas": overlays.with_risk_overlays(
            base, mcfg, snapshot.class_bucket
        ),
        "atlas_no_filter": base,
    }
    fixed = reporting.benchmark_strategies(
        mcfg, snapshot.class_bucket, returns, start
    )
    strategies["permanent"] = fixed["permanent"]
    strategies["sixty_forty"] = fixed["sixty_forty"]
    index_weights = pd.Series(0.0, index=returns.columns)
    index_weights[market["index_ticker"]] = 1.0
    strategies["index"] = lambda as_of, window: index_weights

    results = {k: backtest.run(fn, returns, mcfg)
               for k, fn in strategies.items()}
    info = {
        "eligible": list(eligible),
        "first_day": str(returns.index[0].date()),
        "anomaly_weeks": sum(
            bool(v.get("fired")) for v in anomaly_log.values()
        ),
        "weeks": len(bl_log),
    }
    return results, info


def stress_costs(
    results: dict[str, backtest.BacktestResult], multiplier: float
) -> dict[str, pd.Series]:
    """Daily returns if every trade had cost `multiplier` times more."""
    return {
        name: r.daily_returns
        - (multiplier - 1.0) * r.costs.reindex(r.daily_returns.index)
        for name, r in results.items()
    }


def window_stats(
    daily_returns: pd.Series,
    rf_series: pd.Series,
    start: str | pd.Timestamp,
    end: str | pd.Timestamp,
) -> dict:
    """Return, volatility, excess Sharpe and worst drop over a window.
    Years are calendar years: Tokyo and Shanghai trade fewer days than
    the 252 assumed elsewhere."""
    r = daily_returns.loc[start:end]
    years = (r.index[-1] - r.index[0]).days / 365.25
    per_year = len(r) / years
    rf = rf_series.reindex(r.index)
    return {
        "return": float(metrics.ann_return(r, per_year)),
        "vol": float(metrics.ann_vol(r, per_year)),
        "sharpe": float(metrics.sharpe(r, rf, per_year)),
        "max_drawdown": float(metrics.max_drawdown(r)),
        "growth_of_100": float(100.0 * (1.0 + r).prod()),
        "cash_rate": float(rf.mean()),
    }
