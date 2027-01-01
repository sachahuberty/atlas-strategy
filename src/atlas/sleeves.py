"""Sleeve mix: four simple strategies held side by side (step 3).

Each sleeve turns data known at a weekly decision date into long-only
weights that sum to 1. Each averages many parameter settings instead of
relying on one, because the best single setting did not stay the best
(docs/STEP3_RESULTS.md). The mix is their plain average.

- equity:   S&P 500 and Nasdaq while the stock market trends up and is
            calm, otherwise the strongest defensive assets.
- risk:     risk-weighted assets (inverse volatility, equal risk
            contribution), only those in an uptrend.
- momentum: the assets with the best recent returns, cut when emerging
            markets or bonds weaken (the "canary" assets).
- forecast: the assets ranked best by machine-learning forecasts
            (`sleeve_models`), with the same canary.

Every function works on all decision dates at once; row t only uses
returns up to date t (tested in tests/test_sleeves.py).
"""

from __future__ import annotations

import itertools
from typing import Callable

import numpy as np
import pandas as pd

MONTH = 21
ANNUAL = 252


# ------------------------------------------------------------- signals
def price_index(returns: pd.DataFrame) -> pd.DataFrame:
    """Total-return index, NaN before an asset's first return."""
    prices = (1.0 + returns.fillna(0.0)).cumprod()
    return prices.where(returns.notna().cummax())


def momentum(prices: pd.DataFrame, months: int) -> pd.DataFrame:
    """Return over the last `months` months of 21 trading days."""
    return prices / prices.shift(months * MONTH) - 1.0


def banded_trend(prices: pd.DataFrame, window: int, band: float) -> pd.DataFrame:
    """1 above the moving average, 0 below; the state only flips once the
    price is `band` beyond the average, which avoids whipsaws."""
    gap = prices / prices.rolling(window).mean() - 1.0
    state = np.where(gap > band, 1.0, np.where(gap < -band, 0.0, np.nan))
    return pd.DataFrame(state, gap.index, gap.columns).ffill().fillna(0.0)


def variance_clock_average(
    returns: pd.DataFrame, prices: pd.DataFrame, cfg: dict
) -> pd.DataFrame:
    """Moving average on a variance clock (course session 7, "time
    dilation"): the look-back holds the variance of `days` average days,
    so it shortens when markets move fast."""
    days, lo, hi = cfg["days"], cfg["min_days"], cfg["max_days"]
    out = pd.DataFrame(np.nan, prices.index, prices.columns)
    for col in prices:
        price = prices[col].to_numpy()
        valid = np.flatnonzero(~np.isnan(price))
        if len(valid) <= ANNUAL:
            continue
        first = valid[0]
        var = np.concatenate([[0.0], np.cumsum(returns[col].fillna(0.0) ** 2)])
        cum = np.concatenate([[0.0], np.cumsum(np.nan_to_num(price))])
        end = np.arange(first + ANNUAL, len(price)) + 1
        budget = days * (var[end] - var[first]) / (end - first)
        start = np.searchsorted(var, var[end] - budget)
        start = np.minimum(np.maximum(start, np.maximum(first, end - hi)), end - lo)
        out.iloc[end - 1, out.columns.get_loc(col)] = (
            cum[end] - cum[start]
        ) / (end - start)
    return out


def trend_score(returns: pd.DataFrame, prices: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Mean of the banded 200-day trend and the variance-clock trend."""
    tcfg = cfg["sleeve_mix"]["trend"]
    clock = variance_clock_average(returns, prices, tcfg["variance_clock"])
    fast = (prices / clock - 1.0 > 0).astype(float)
    return (banded_trend(prices, tcfg["window_days"], tcfg["band"]) + fast) / 2.0


def calm_volatility(market: pd.Series, cfg: dict) -> pd.Series:
    """1 while the market's short-term volatility is below its own past
    quantile, else 0."""
    vcfg = cfg["sleeve_mix"]["calm"]
    vol = market.rolling(vcfg["vol_window_days"]).std()
    limit = vol.expanding(ANNUAL).quantile(vcfg["vol_quantile"])
    return (vol < limit).astype(float)


def canary_share(prices: pd.DataFrame, cfg: dict) -> pd.Series:
    """Share of canary assets with positive fast momentum (Keller 2018)."""
    fast = (
        12 * momentum(prices, 1) + 4 * momentum(prices, 3)
        + 2 * momentum(prices, 6) + momentum(prices, 12)
    )
    return (fast[cfg["sleeve_mix"]["canary"]] > 0).mean(axis=1)


# ------------------------------------------------------------- weights
def inverse_vol_weights(cov: np.ndarray) -> np.ndarray:
    weights = 1.0 / np.sqrt(np.diag(cov))
    return weights / weights.sum()


def equal_risk_weights(cov: np.ndarray, tol: float = 1e-8) -> np.ndarray:
    """Equal risk contribution by cyclical coordinate descent. Uncapped,
    unlike `allocation.risk_parity`, and fast enough to average many."""
    n = len(cov)
    cov = cov / np.trace(cov) * n
    diag = np.diag(cov)
    x = 1.0 / np.sqrt(diag)
    for _ in range(200):
        previous = x.copy()
        for i in range(n):
            rest = cov[i] @ x - diag[i] * x[i]
            x[i] = (-rest + np.sqrt(rest**2 + 4 * diag[i] / n)) / (2 * diag[i])
        if np.max(np.abs(x - previous) / previous) < tol:
            break
    return x / x.sum()


WEIGHTINGS = {"inverse_vol": inverse_vol_weights, "equal_risk": equal_risk_weights}


def _risk_weights(
    returns: pd.DataFrame,
    dates: pd.DatetimeIndex,
    names: list[str],
    weighting: str,
    lookback: int,
    cfg: dict,
    selected: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Risk-based weights at each date among available (and selected)
    assets; a date with none gets zeros."""
    shrink = cfg["sleeve_mix"]["covariance_shrinkage"]
    usable = (returns[names].notna().cumsum() >= cfg["sleeve_mix"]["min_history_days"]).loc[dates]
    if selected is not None:
        usable &= selected[names]
    data = returns[names].fillna(0.0).to_numpy()
    usable = usable.to_numpy()
    out = np.zeros((len(dates), len(names)))
    for row, pos in enumerate(returns.index.get_indexer(dates)):
        ix = np.flatnonzero(usable[row])
        if len(ix) == 1:
            out[row, ix] = 1.0
        if len(ix) < 2:
            continue
        cov = np.cov(data[max(0, pos + 1 - lookback):pos + 1].T)
        cov = (1 - shrink) * cov + shrink * np.diag(np.diag(cov))
        cov += 1e-10 * np.eye(len(names))
        out[row, ix] = WEIGHTINGS[weighting](cov[np.ix_(ix, ix)])
    return pd.DataFrame(out, dates, names)


def _top(score: pd.DataFrame, k: int) -> pd.DataFrame:
    return score.rank(axis=1, ascending=False, method="first") <= k


def _expand(weights: pd.DataFrame, tickers: pd.Index) -> pd.DataFrame:
    return weights.reindex(columns=tickers).fillna(0.0)


def _mean(frames: list[pd.DataFrame]) -> pd.DataFrame:
    return sum(frames) / len(frames)


class SleeveInputs:
    """Signals shared by the sleeves, at the decision dates only."""

    def __init__(self, returns: pd.DataFrame, dates: pd.DatetimeIndex, cfg: dict):
        mcfg = cfg["sleeve_mix"]
        self.returns, self.dates, self.cfg = returns, dates, cfg
        self.tickers = returns.columns
        self.prices = price_index(returns)
        self.trend = trend_score(returns, self.prices, cfg).loc[dates]
        self.canary = canary_share(self.prices, cfg).loc[dates]
        self.low_vol = calm_volatility(returns[mcfg["equity"]["market"]], cfg).loc[dates]
        self.defensive = self._defensive()

    def score(self, kind: str) -> pd.DataFrame:
        """Momentum score named as in `sleeve_mix.momentum.scores`."""
        if kind == "average_1_3_6_12":
            full = sum(momentum(self.prices, m) for m in (1, 3, 6, 12)) / 4
        elif kind.startswith("return_"):
            full = momentum(self.prices, int(kind.split("_")[1][:-1]))
        elif kind.startswith("sma_"):
            window = int(kind.split("_")[1][:-1]) * MONTH
            full = self.prices / self.prices.rolling(window).mean() - 1.0
        else:
            raise ValueError(f"unknown momentum score {kind!r}")
        return full.loc[self.dates]

    def _defensive(self) -> pd.DataFrame:
        """Equal weight in the strongest defensive assets; an asset weaker
        than cash is replaced by cash."""
        dcfg = self.cfg["sleeve_mix"]["defensive"]
        cash = dcfg["cash"]
        score = self.score(dcfg["score"])[dcfg["assets"] + [cash]]
        keep = _top(score, dcfg["top"]) & score.gt(score[cash].fillna(0.0), axis=0)
        keep[cash] = False
        out = _expand(keep.astype(float) / dcfg["top"], self.tickers)
        out[cash] = 1.0 - out.sum(axis=1)
        return out

    def fill_defensive(self, weights: pd.DataFrame) -> pd.DataFrame:
        weights = _expand(weights, self.tickers)
        rest = (1.0 - weights.sum(axis=1)).clip(lower=0.0)
        return weights + self.defensive.mul(rest, axis=0)


# ------------------------------------------------------------- sleeves
def equity_sleeve(inp: SleeveInputs, normal: pd.Series) -> pd.DataFrame:
    """Equities x trend x calm; `normal` is the share of autoencoders
    that see nothing unusual (`sleeve_models.normality`)."""
    ecfg = inp.cfg["sleeve_mix"]["equity"]
    calm = (normal.reindex(inp.dates) + inp.low_vol) / 2.0
    risk_on = inp.trend[ecfg["market"]] * calm
    held = pd.DataFrame(
        {t: risk_on / len(ecfg["assets"]) for t in ecfg["assets"]}
    )
    return inp.fill_defensive(held)


def risk_sleeve(inp: SleeveInputs) -> pd.DataFrame:
    """Risk-weighted assets in an uptrend, scaled back up to fully
    invested while at least `full_above` of the base weight trends up."""
    rcfg = inp.cfg["sleeve_mix"]["risk"]
    cash = inp.cfg["sleeve_mix"]["defensive"]["cash"]
    out = []
    for uni, how, lookback in itertools.product(
        rcfg["universes"], rcfg["weightings"], rcfg["lookback_days"]
    ):
        names = inp.cfg["sleeve_mix"]["universes"][uni]
        base = _risk_weights(inp.returns, inp.dates, names, how, lookback, inp.cfg)
        held = base * inp.trend[names]
        total = held.sum(axis=1)
        held = held.div(total.replace(0.0, np.nan), axis=0).fillna(0.0)
        held = held.mul((total / rcfg["full_above"]).clip(upper=1.0), axis=0)
        held = _expand(held, inp.tickers)
        held[cash] += (1.0 - held.sum(axis=1)).clip(lower=0.0)
        out.append(held)
    return _mean(out)


def _rotation(inp: SleeveInputs, score: pd.DataFrame, names: list[str], top: int) -> pd.DataFrame:
    icfg = inp.cfg["sleeve_mix"]["rotation"]
    picked = _top(score[names], top)
    held = _risk_weights(
        inp.returns, inp.dates, names, icfg["weighting"],
        icfg["lookback_days"], inp.cfg, picked,
    )
    return inp.fill_defensive(held.mul(inp.canary, axis=0))


def _smooth(inp: SleeveInputs, weights: pd.DataFrame) -> pd.DataFrame:
    weeks = inp.cfg["sleeve_mix"]["rotation"]["smoothing_weeks"]
    return weights.rolling(weeks, min_periods=1).mean()


def momentum_sleeve(inp: SleeveInputs) -> pd.DataFrame:
    mcfg = inp.cfg["sleeve_mix"]["momentum"]
    unis = inp.cfg["sleeve_mix"]["universes"]
    return _smooth(inp, _mean([
        _rotation(inp, inp.score(kind), unis[uni], top)
        for uni, kind, top in itertools.product(
            mcfg["universes"], mcfg["scores"], mcfg["top"]
        )
    ]))


def forecast_sleeve(inp: SleeveInputs, forecast: pd.DataFrame) -> pd.DataFrame:
    """`forecast`: one score per (decision date, ticker), higher = better
    (`sleeve_models.forecasts`)."""
    fcfg = inp.cfg["sleeve_mix"]["forecast"]
    unis = inp.cfg["sleeve_mix"]["universes"]
    score = forecast.reindex(index=inp.dates, columns=inp.tickers)
    return _smooth(inp, _mean([
        _rotation(inp, score, unis[uni], top)
        for uni, top in itertools.product(fcfg["universes"], fcfg["top"])
    ]))


def sleeve_weights(
    returns: pd.DataFrame,
    dates: pd.DatetimeIndex,
    cfg: dict,
    normal: pd.Series,
    forecast: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Target weights of every sleeve at every decision date."""
    inp = SleeveInputs(returns, dates, cfg)
    return {
        "equity": equity_sleeve(inp, normal),
        "risk": risk_sleeve(inp),
        "momentum": momentum_sleeve(inp),
        "forecast": forecast_sleeve(inp, forecast),
    }


def mix(sleeves: dict[str, pd.DataFrame], cfg: dict) -> pd.DataFrame:
    """Blend the sleeves with `sleeve_mix.shares` (normalised to 1)."""
    shares = pd.Series(cfg["sleeve_mix"]["shares"], dtype=float)
    shares = shares[shares > 0] / shares[shares > 0].sum()
    return sum(sleeves[name] * share for name, share in shares.items())


def as_strategy(targets: pd.DataFrame) -> Callable[[pd.Timestamp, pd.DataFrame], pd.Series]:
    """Adapt precomputed targets to `backtest.run`'s strategy interface."""

    def strategy(as_of: pd.Timestamp, _window: pd.DataFrame) -> pd.Series:
        return targets.loc[as_of]

    return strategy
