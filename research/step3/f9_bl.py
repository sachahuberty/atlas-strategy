"""Family 9: Atlas's own recipe (views + mean-variance optimiser) fed with
momentum or machine-learning views. Posterior = equilibrium return of a
60/40-style prior plus a view proportional to signal x volatility."""
import itertools
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from numba import njit
import blocks as B, f2_risk as F2, f6_sleeves as F, lib


@njit(cache=True)
def _proj(v, cap):
    """Project on {0 <= w <= cap, sum w <= 1}."""
    w = np.minimum(np.maximum(v, 0.0), cap)
    if w.sum() <= 1.0:
        return w
    lo, hi = 0.0, v.max()
    for _ in range(60):
        m = (lo + hi) / 2
        if np.minimum(np.maximum(v - m, 0.0), cap).sum() > 1.0:
            lo = m
        else:
            hi = m
    return np.minimum(np.maximum(v - hi, 0.0), cap)


@njit(cache=True)
def solve(mu, S, lam, cap):
    n = len(mu); w = np.zeros(n); y = w.copy(); t = 1.0
    L = lam * np.trace(S)
    for _ in range(300):
        nw = _proj(y + (mu - lam * (S @ y)) / L, cap)
        nt = (1 + np.sqrt(1 + 4 * t * t)) / 2
        y = nw + (t - 1) / nt * (nw - w)
        d = np.abs(nw - w).max(); w = nw; t = nt
        if d < 1e-7:
            break
    return w


GRID = list(itertools.product(["mom", "ml", "momml"], ["core5", "multi9", "div13"], [.25, .5, 1.0], [2., 4., 8.], [.35, .5, 1.0], [0.0, 0.5]))
NAMES = ["view", "uni", "strength", "lam", "cap", "prior"]


def views(c, pred):
    vol = c.r.rolling(252).std().loc[c.dates] * np.sqrt(252)
    z = sum((c.mom(f"{k}m") - ((c.cashnav / c.cashnav.shift(k * 21) - 1).loc[c.dates]).to_numpy()[:, None])
            / (vol * np.sqrt(k / 12)) for k in (3, 6, 12)) / 3
    m = pred["avg|rank"].reindex(index=c.dates, columns=c.cols)
    m = m / 0.5 if m.abs().stack().std() < .02 else m / m.stack().std()
    zc = z.clip(-2, 2)
    return {"mom": zc, "ml": m.clip(-2, 2) + .3, "momml": (zc + m.clip(-2, 2) + .3) / 2}


def one(key):
    view, uni, st, lam, cap, prior = key
    n = B.UNIVERSES[uni]; z = V[view][n].fillna(-1).to_numpy(); cov = CTX.cov(n, 126)
    eq = np.array([x in B.EQUITY for x in n], float); w0 = .6 * eq / eq.sum() + .4 * (1 - eq) / (1 - eq).sum()
    W = np.zeros((len(CTX.dates), len(n)))
    for i, S in enumerate(cov):
        S = S * 252
        W[i] = solve(st * z[i] * np.sqrt(np.diag(S)) + prior * 2.5 * S @ w0, S, lam, cap)
    w = B.fill_cash(pd.DataFrame(W, CTX.dates, n)).rolling(4, min_periods=1).mean()
    d = CTX.dates[CTX.dates >= "2010"]
    x, to = CTX.sim(w.loc[d])
    return {**dict(zip(NAMES, key)), **lib.score(x, CTX.rf, pd.Timestamp("2010-02-01"), pd.Timestamp("2016-01-01")), "to": to["2010":].sum() / 12}


CTX = V = None
if __name__ == "__main__":
    CTX = B.Ctx(); V = views(CTX, pd.read_pickle(f"/home/user/research/f5_pred{F.TAG}.pkl"))
    for u in ("core5", "multi9", "div13"): CTX.cov(B.UNIVERSES[u], 126)
    with ProcessPoolExecutor(3) as ex: d = pd.DataFrame(ex.map(one, GRID, chunksize=8))
    d.to_pickle(f"/home/user/research/f9{F.TAG}.pkl"); m = ["ret", "vol", "sharpe", "dd", "s1", "s2", "score", "to"]
    print(len(d))
    for c in NAMES: print(d.groupby(c)[m].mean().round(3).to_string())
    print(d.sort_values("score", ascending=False).head(8).round(3).to_string())
