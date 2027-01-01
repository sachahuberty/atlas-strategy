"""Fast research engine for step 3 (docs/STEP3_PROTOCOL.md).

`simulate` reproduces `atlas.backtest.run`'s accounting in numba (checked
by `check_engine.py`), so thousands of variants can be evaluated.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from atlas import backtest, data, universe

RAW = Path(data.RAW_DIR)
KEY = (
    "prices_ACWI-AGG-BIL-BSV-DBC-EFA-GLD-HYG-IEF-IWM-LQD-QQQ-SHY-SLV-SPY-"
    "TIP-TLT-USO-VEA-VNQ-VTI-VWO_"
)
IS_END = pd.Timestamp("2021-12-31")
TEST_START = pd.Timestamp("2022-01-01")
TEST_END = pd.Timestamp("2026-10-22")
SEL_START = pd.Timestamp("2008-01-01")
SPLIT = pd.Timestamp("2015-01-01")
# What a bond buyer could expect at the end of 2021: roughly the yield on
# offer then, in excess of a T-bill near zero (high yield net of defaults).
BOND_EXCESS_2021 = {"TLT": 0.019, "IEF": 0.015, "LQD": 0.023, "HYG": 0.025,
                    "TIP": 0.015, "AGG": 0.017, "BSV": 0.009, "SHY": 0.005}


def load(allow_test: bool = False):
    """Daily returns (2006 on), daily cash rate, asset classes. Data after
    2021 is only returned when the caller asks for it AND the environment
    variable ATLAS_STEP3_TEST=1 is set (the final test only)."""
    old = pd.read_parquet(RAW / f"{KEY}2006-01-01_latest_20260726.parquet")
    new = pd.read_parquet(RAW / f"{KEY}2010-01-01_latest_20261024.parquet")
    cols = sorted(new.columns)
    r_old = old[cols].ffill().pct_change(fill_method=None)
    r_new = new[cols].ffill().pct_change(fill_method=None)
    cut = new.index[1]
    r = pd.concat([r_old.loc[r_old.index < cut], r_new.loc[cut:]]).iloc[1:]
    rf_raw = pd.read_parquet(
        RAW / "macro_DTB3_2010-01-01_latest_20261024.parquet"
    )["DTB3"]
    rf = (rf_raw / 100.0).reindex(r.index).ffill() / 252.0
    rf = rf.where(r.index >= cut, r["BIL"].clip(lower=0.0)).fillna(0.0)
    end = TEST_END
    if not (allow_test and os.environ.get("ATLAS_STEP3_TEST") == "1"):
        end = IS_END
    buckets = universe.load_universe(IS_END)["class_bucket"].reindex(cols)
    r, rf = r.loc[:end], rf.loc[:end]
    if os.environ.get("ATLAS_STEP3_STRESS") == "1":
        r = remove_bond_tailwind(r, rf)
    return r, rf, buckets


def remove_bond_tailwind(r: pd.DataFrame, rf: pd.Series) -> pd.DataFrame:
    """Shift every bond ETF's daily returns by a constant so that its
    2008-2021 mean excess return equals what end-2021 yields offered.
    Signals and portfolio returns both use the shifted series."""
    r = r.copy()
    window = slice(SEL_START, IS_END)
    for t, mu in BOND_EXCESS_2021.items():
        past = (r[t] - rf).loc[window].mean() * 252
        r[t] = r[t] - max(past - mu, 0.0) / 252
    return r


@njit(cache=True)
def _sim(R, is_dec, targets, cost, cap, band, lag):
    T, N = R.shape
    w = np.zeros(N)
    out = np.zeros(T)
    turn = np.zeros(T)
    W = np.zeros((T, N))
    pend = np.zeros((T + lag + 2, N))
    pend_to = np.zeros(T + lag + 2)
    has = np.zeros(T + lag + 2, dtype=np.bool_)
    funded = False
    for t in range(T):
        c = 0.0
        if has[t]:
            w = w + pend[t]
            c = cost * pend_to[t]
        pr = 0.0
        for i in range(N):
            pr += w[i] * R[t, i]
        out[t] = pr - c
        g = w * (1.0 + R[t])
        s = g.sum()
        if s > 1e-12:
            w = g / s
        else:
            w = g
        W[t] = w
        if is_dec[t] and not np.isnan(targets[t, 0]):
            trade = targets[t] - w
            wanted = np.abs(trade).sum() / 2.0
            k = t + 1 + lag
            if not funded:
                pend[k] = trade
                pend_to[k] = wanted
                has[k] = True
                funded = True
                turn[t] = wanted
            elif wanted >= band:
                sc = 1.0 if wanted <= cap else cap / wanted
                pend[k] = trade * sc
                pend_to[k] = wanted * sc
                has[k] = True
                turn[t] = wanted * sc
    return out, turn, W


def simulate(targets: pd.DataFrame, r: pd.DataFrame, cost_bps=10.0,
             cap=1.0, band=0.005, lag=0, weights=False):
    """Backtest weekly `targets` (rows = decision dates) over `r`."""
    R = r.fillna(0.0).to_numpy()
    tm = np.full(R.shape, np.nan)
    pos = r.index.get_indexer(targets.index)
    tm[pos] = targets.reindex(columns=r.columns).fillna(0.0).to_numpy()
    dec = np.zeros(len(r), dtype=np.bool_)
    dec[pos] = True
    out, turn, W = _sim(R, dec, tm, cost_bps / 1e4, cap, band, lag)
    ret = pd.Series(out, index=r.index)
    if weights:
        return ret, pd.Series(turn, index=r.index), pd.DataFrame(
            W, index=r.index, columns=r.columns
        )
    return ret, pd.Series(turn, index=r.index)


def decision_dates(r: pd.DataFrame, start="2007-06-01") -> pd.DatetimeIndex:
    d = pd.DatetimeIndex(sorted(backtest.week_end_dates(r.index)))
    return d[d >= pd.Timestamp(start)]


def sharpe(x: pd.Series, rf: pd.Series) -> float:
    e = (x - rf.reindex(x.index)).to_numpy()
    s = e.std(ddof=1)
    return float(e.mean() / s * np.sqrt(252)) if s > 0 else 0.0


def stats(x: pd.Series, rf: pd.Series, a, b) -> dict:
    x = x.loc[a:b]
    nav = (1 + x).cumprod()
    dd = (nav / nav.cummax().clip(lower=1.0) - 1).min()
    return {
        "ret": float(nav.iloc[-1] ** (252 / len(x)) - 1),
        "vol": float(x.std(ddof=1) * np.sqrt(252)),
        "sharpe": sharpe(x, rf),
        "dd": float(dd),
    }


def score(x: pd.Series, rf: pd.Series, a=SEL_START, mid=SPLIT, b=IS_END):
    """Selection score: the lower of the two halves' excess Sharpe."""
    full = stats(x, rf, a, b)
    s1 = sharpe(x.loc[a:mid - pd.Timedelta(days=1)], rf)
    s2 = sharpe(x.loc[mid:b], rf)
    return {**full, "s1": s1, "s2": s2, "score": min(s1, s2)}
