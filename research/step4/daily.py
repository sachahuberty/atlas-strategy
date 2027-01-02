"""Exact daily backtest of a table of weekly target weights, allowing
borrowing and short positions."""
import numpy as np
import pandas as pd
from numba import njit


@njit(cache=True)
def _run(R, rf, tgt, has, ci, cost, lag, spread, fee):
    T, N = R.shape
    h = np.zeros(N)
    h[ci] = 1.0
    out = np.zeros(T)
    turn = np.zeros(T)
    pend = -1
    for t in range(T):
        if t - 1 - lag >= 0 and has[t - 1 - lag]:
            c = np.abs(tgt[t - 1 - lag] - h).sum() / 2
            if c >= .005:
                h = tgt[t - 1 - lag].copy()
                turn[t] = c
        r = 0.0
        for i in range(N):
            x = rf[t] if i == ci else R[t, i]
            r += h[i] * x
            if h[i] < 0:
                r += h[i] * (spread if i == ci else fee) / 252
        for i in range(N):
            h[i] *= (1 + (rf[t] if i == ci else R[t, i])) / (1 + r)
        out[t] = (1 + r) * (1 - cost * turn[t]) - 1
    return out, turn


def backtest(W: pd.DataFrame, r: pd.DataFrame, rf: pd.Series, cost=.001, lag=0, spread=.01, fee=.005):
    """Trades at the close of the day after the decision (+ `lag` days):
    the decision uses Friday's close, Monday's return is the first earned,
    as in `atlas.backtest`."""
    r = r.loc[W.index[0]:]
    W = W.reindex(columns=r.columns).fillna(0.0)
    t = np.zeros(r.shape)
    has = np.zeros(len(r), np.bool_)
    p = r.index.get_indexer(W.index)
    t[p], has[p] = W.to_numpy(), True
    x, tu = _run(r.fillna(0.0).to_numpy(), rf.reindex(r.index).to_numpy(), t, has, list(r.columns).index("CASH"),
                 cost, lag, spread, fee)
    return pd.Series(x, r.index), pd.Series(tu, r.index)


def stats(x: pd.Series, rf: pd.Series) -> dict:
    e = x - rf.reindex(x.index)
    nav = (1 + x).cumprod()
    return dict(sharpe=e.mean() / e.std() * 252 ** .5, ret=nav.iloc[-1] ** (252 / len(x)) - 1, vol=x.std() * 252 ** .5,
                mdd=(nav / nav.cummax().clip(lower=1.0) - 1).min())
