"""Risk overlays applied after the optimizer (step 2).

Both overlays only ever move weight from risky assets into the cash ETF:
no leverage, no shorting, weights still sum to 1. Cash may therefore
exceed `constraints.per_asset_cap`; no other asset can, because risky
weights are only ever reduced.

Public API:
    trend_filter(weights, returns, cash_ticker, lookback_days)
    vol_target(weights, returns, cash_ticker, target_vol, lookback_days)
    with_risk_overlays(strategy_fn, cfg, class_bucket, record=None)
        -> StrategyFn
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from .metrics import ann_vol

StrategyFn = Callable[[pd.Timestamp, pd.DataFrame], pd.Series]


def _move_to_cash(
    weights: pd.Series, risky_scale: pd.Series | float, cash_ticker: str
) -> pd.Series:
    """Scale risky weights by `risky_scale` and put the rest in cash."""
    out = weights * risky_scale
    out[cash_ticker] = 0.0
    out[cash_ticker] = 1.0 - out.sum()
    return out


def trend_filter(
    weights: pd.Series,
    returns: pd.DataFrame,
    cash_ticker: str,
    lookback_days: int,
) -> pd.Series:
    """Keep an asset only if its price is above its own trailing
    `lookback_days` average; move the rest to cash (Faber 2007). With
    less history than that, weights are returned unchanged."""
    if len(returns) < lookback_days:
        return weights.copy()
    recent = returns.tail(lookback_days).reindex(columns=weights.index)
    prices = (1.0 + recent).cumprod()
    in_trend = prices.iloc[-1] > prices.mean()
    return _move_to_cash(weights, in_trend.astype(float), cash_ticker)


def vol_target(
    weights: pd.Series,
    returns: pd.DataFrame,
    cash_ticker: str,
    target_vol: float,
    lookback_days: int,
) -> pd.Series:
    """Scale risky weights down so the book's trailing volatility is at
    most `target_vol`. Never scales up (no leverage)."""
    if len(returns) < lookback_days:
        return weights.copy()
    recent = returns.tail(lookback_days).reindex(columns=weights.index)
    realized = ann_vol(recent @ weights)
    if not np.isfinite(realized) or realized <= target_vol:
        return weights.copy()
    return _move_to_cash(weights, target_vol / realized, cash_ticker)


def _trend_diagnostics(
    before: pd.Series, after: pd.Series, cash_ticker: str, lookback_days: int
) -> dict:
    """What the trend filter sold this week, for the weekly report."""
    sold = (before - after).drop(cash_ticker)
    sold = sold[sold > 1e-6].sort_values(ascending=False)
    return {
        "lookback_days": lookback_days,
        "cash_ticker": cash_ticker,
        "sold": {t: float(w) for t, w in sold.items()},
        "moved_to_cash": float(sold.sum()),
    }


def with_risk_overlays(
    strategy_fn: StrategyFn,
    cfg: dict,
    class_bucket: pd.Series,
    record: Callable[[dict], None] | None = None,
) -> StrategyFn:
    """Wrap `strategy_fn` with whichever overlays `cfg["overlays"]`
    enables: trend filter first, then volatility target on what is left.
    Returns `strategy_fn` itself when both are off. `record`, if given,
    receives `{"trend_filter": ...}` at every decision."""
    ocfg = cfg.get("overlays", {})
    trend = ocfg.get("trend_filter", {})
    vol = ocfg.get("vol_target", {})
    if not trend.get("enabled", False) and not vol.get("enabled", False):
        return strategy_fn
    cash_ticker = class_bucket[class_bucket == "cash"].index[0]

    def strategy_fn_with_overlays(
        as_of: pd.Timestamp, window: pd.DataFrame
    ) -> pd.Series:
        weights = strategy_fn(as_of, window)
        if trend.get("enabled", False):
            before = weights
            weights = trend_filter(
                before, window, cash_ticker, trend["lookback_days"]
            )
            if record is not None:
                record({"trend_filter": _trend_diagnostics(
                    before, weights, cash_ticker, trend["lookback_days"]
                )})
        if vol.get("enabled", False):
            weights = vol_target(
                weights, window, cash_ticker, vol["target_vol"],
                vol["lookback_days"],
            )
        return weights

    return strategy_fn_with_overlays
