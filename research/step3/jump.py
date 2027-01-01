"""Statistical jump model (Shu, Yu and Mulvey 2024): two states, a fixed
penalty for switching, refitted each January on past data, online state
read by dynamic programming on data up to the decision date."""
import numpy as np
import pandas as pd
from numba import njit


@njit(cache=True)
def _viterbi_last(L, lam):
    """State at each t given losses up to t only."""
    T = L.shape[0]
    out = np.zeros(T, np.int64)
    v0, v1 = L[0, 0], L[0, 1]
    out[0] = 0 if v0 <= v1 else 1
    for t in range(1, T):
        n0 = L[t, 0] + min(v0, v1 + lam)
        n1 = L[t, 1] + min(v1, v0 + lam)
        v0, v1 = n0, n1
        out[t] = 0 if v0 <= v1 else 1
    return out


@njit(cache=True)
def _path(L, lam):
    T = L.shape[0]
    bp = np.zeros((T, 2), np.int64)
    v = L[0].copy()
    for t in range(1, T):
        n = np.zeros(2)
        for s in range(2):
            o = 1 - s
            if v[s] <= v[o] + lam:
                n[s] = v[s] + L[t, s]
                bp[t, s] = s
            else:
                n[s] = v[o] + lam + L[t, s]
                bp[t, s] = o
        v = n
    st = np.zeros(T, np.int64)
    st[-1] = 0 if v[0] <= v[1] else 1
    for t in range(T - 1, 0, -1):
        st[t - 1] = bp[t, st[t]]
    return st


def _features(x):
    dd = np.sqrt((x.clip(upper=0) ** 2).ewm(halflife=10).mean())
    out = pd.DataFrame({"dd10": np.log(dd + 1e-6)})
    for hl in (20, 60):
        m = x.ewm(halflife=hl).mean()
        d = np.sqrt((x.clip(upper=0) ** 2).ewm(halflife=hl).mean())
        out[f"sortino{hl}"] = m / (d + 1e-6)
    return out


def _fit(Z, lam, seeds=5):
    best = None
    rng = np.random.default_rng(0)
    for _ in range(seeds):
        C = Z[rng.choice(len(Z), 2, replace=False)]
        prev = None
        for _ in range(30):
            L = 0.5 * ((Z[:, None] - C[None]) ** 2).sum(axis=2)
            s = _path(L, lam)
            if prev is not None and (s == prev).all():
                break
            prev = s
            C = np.array([Z[s == k].mean(axis=0) if (s == k).any() else Z[rng.integers(len(Z))]
                          for k in (0, 1)])
        obj = L[np.arange(len(Z)), s].sum() + lam * (np.diff(s) != 0).sum()
        if best is None or obj < best[0]:
            best = (obj, C, s)
    return best[1], best[2]


def signal(ret, rf, dates, lam=50.0, min_days=400):
    """1 = bull state for one asset at each decision date."""
    x = (ret - rf).dropna()
    f = _features(x).iloc[20:]
    sig = pd.Series(np.nan, dates)
    for y in sorted({d.year for d in dates if d.year >= 2001}):
        tr = f.loc[:f"{y - 1}-12-31"]
        if len(tr) < min_days:
            continue
        mu, sd = tr.mean(), tr.std()
        C, s = _fit(((tr - mu) / sd).to_numpy(), lam)
        xr = x.reindex(tr.index).to_numpy()
        m = [xr[s == k].mean() if (s == k).any() else -1.0 for k in (0, 1)]
        bull = int(np.argmax(m))
        full = f.loc[:f"{y}-12-31"]
        Z = ((full - mu) / sd).to_numpy()
        st = _viterbi_last(0.5 * ((Z[:, None] - C[None]) ** 2).sum(axis=2), lam)
        d = dates[dates.year == y]
        sig.loc[d] = (pd.Series(st, full.index).reindex(d, method="ffill") == bull).astype(float).to_numpy()
    return sig
