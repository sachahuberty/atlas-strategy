"""Building blocks shared by the step 3 families (selection data only)."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from numba import njit

import lib

CASH = "BIL"
M = 21
EQUITY = "SPY QQQ IWM EFA VWO VNQ".split()
UNIVERSES = {
    "core5": "SPY QQQ GLD TLT IEF".split(),
    "div13": "SPY QQQ IWM EFA VWO VNQ DBC GLD TLT IEF LQD HYG TIP".split(),
    "multi9": "SPY QQQ IWM EFA VWO VNQ GLD IEF TLT".split(),
    "baa11": "SPY QQQ IWM EFA VWO VNQ DBC GLD TLT HYG LQD".split(),
    "eqgold": "SPY QQQ GLD".split(),
    "simple4": "SPY GLD IEF DBC".split(),
}


@njit(cache=True)
def erc(S):
    """Equal risk contribution weights (cyclical coordinate descent)."""
    n = S.shape[0]
    x = 1.0 / np.sqrt(np.diag(S).copy())
    b = 1.0 / n
    for _ in range(200):
        mx = 0.0
        for i in range(n):
            a = S[i, i]
            c = S[i] @ x - a * x[i]
            new = (-c + np.sqrt(c * c + 4 * a * b)) / (2 * a)
            mx = max(mx, abs(new - x[i]) / (abs(x[i]) + 1e-12))
            x[i] = new
        if mx < 1e-8:
            break
    return x / x.sum()


@njit(cache=True)
def gmv(S):
    """Long-only minimum variance: min y'Sy/2 - sum(y), y >= 0, rescaled."""
    n = S.shape[0]
    y = 1.0 / np.diag(S).copy() / n
    for _ in range(2000):
        mx = 0.0
        for i in range(n):
            c = S[i] @ y - S[i, i] * y[i]
            new = max((1.0 - c) / S[i, i], 0.0)
            mx = max(mx, abs(new - y[i]) * S[i, i])
            y[i] = new
        if mx < 1e-7:
            break
    return y / y.sum()


def hrp(S):
    """Hierarchical risk parity (single linkage, course session 4)."""
    from scipy.cluster.hierarchy import leaves_list, linkage
    from scipy.spatial.distance import squareform
    d = np.sqrt(np.diag(S))
    C = np.clip(S / np.outer(d, d), -1, 1)
    D = np.sqrt((1 - C) / 2)
    np.fill_diagonal(D, 0)
    order = leaves_list(linkage(squareform(D, checks=False), "single"))
    w = np.ones(len(S))

    def var(ix):
        s = S[np.ix_(ix, ix)]
        iv = 1 / np.diag(s)
        iv /= iv.sum()
        return iv @ s @ iv

    stack = [order]
    while stack:
        ix = stack.pop()
        if len(ix) < 2:
            continue
        a, b = ix[:len(ix) // 2], ix[len(ix) // 2:]
        va, vb = var(a), var(b)
        w[a] *= 1 - va / (va + vb)
        w[b] *= va / (va + vb)
        stack += [a, b]
    return w / w.sum()


class Ctx:
    """Everything known at each weekly decision date."""

    def __init__(self, allow_test=False):
        self.r, self.rf, self.buckets = lib.load(allow_test)
        self.dates = lib.decision_dates(self.r)
        self.cols = list(self.r.columns)
        r = self.r
        p = (1 + r.fillna(0.0)).cumprod()
        self.p = p.where(r.notna().cummax())
        self.cashnav = (1 + self.rf).cumprod()
        self.pos = r.index.get_indexer(self.dates)
        self.R = r.fillna(0.0).to_numpy()
        self._cov = {}
        self._sig = {}

    def cov(self, names, lb, hl=None):
        """List of covariance matrices (daily) at each date."""
        key = (tuple(names), lb)
        if key not in self._cov:
            X = self.R[:, [self.cols.index(c) for c in names]]
            out = []
            for t in self.pos:
                x = X[max(0, t + 1 - lb):t + 1]
                S = np.cov(x.T)
                S = 0.9 * S + 0.1 * np.diag(np.diag(S)) + 1e-10 * np.eye(len(names))
                out.append(S)
            self._cov[key] = out
        return self._cov[key]

    def mom(self, kind):
        """Signal matrix at decision dates."""
        if kind in self._sig:
            return self._sig[kind]
        p = self.p
        m = lambda k: p / p.shift(k * M) - 1
        if kind == "13612U":
            s = (m(1) + m(3) + m(6) + m(12)) / 4
        elif kind == "13612W":
            s = (12 * m(1) + 4 * m(3) + 2 * m(6) + m(12)) / 4
        elif kind.endswith("m"):
            s = m(int(kind[:-1]))
        elif kind.startswith("sma"):
            s = p / p.rolling(int(kind[3:])).mean() - 1
        elif kind == "vsma":
            s = p / variance_clock_sma(p, self.r, 200) - 1
        else:
            raise ValueError(kind)
        self._sig[kind] = s.loc[self.dates]
        return self._sig[kind]

    def trend(self, kind):
        """Trend score in [0, 1] per asset at decision dates."""
        if kind == "none":
            return pd.DataFrame(1.0, self.dates, self.cols)
        if kind == "blend":      # share of 1, 3, 6, 12-month returns above cash
            out = 0
            for k in (1, 3, 6, 12):
                c = (self.cashnav / self.cashnav.shift(k * M) - 1).loc[self.dates]
                out = out + self.mom(f"{k}m").gt(c, axis=0).astype(float) / 4
            return out
        if kind == "blend_slow":
            out = 0
            for k in (6, 9, 12):
                c = (self.cashnav / self.cashnav.shift(k * M) - 1).loc[self.dates]
                out = out + self.mom(f"{k}m").gt(c, axis=0).astype(float) / 3
            return out
        if kind == "12m":
            c = (self.cashnav / self.cashnav.shift(12 * M) - 1).loc[self.dates]
            return self.mom("12m").gt(c, axis=0).astype(float)
        if kind == "chan":       # 12-month up and a short-term pullback adds
            up = self.trend("12m")
            p = self.p
            dip = ((p < p.shift(30)) & (p > p.shift(40))).loc[self.dates]
            return (up * 0.75 + up * dip * 0.25).clip(0, 1)
        if kind == "band":       # 200-day average, 2% band against whipsaws
            x = self.p / self.p.rolling(200).mean() - 1
            st = pd.DataFrame(np.where(x > .02, 1.0, np.where(x < -.02, 0.0, np.nan)),
                              x.index, x.columns).ffill().fillna(0.0)
            return st.loc[self.dates]
        if kind == "t2":         # banded average and variance-clock average
            return (self.trend("band") + self.trend("vsma")) / 2
        return (self.mom(kind) > 0).astype(float)

    def sim(self, w, **kw):
        return lib.simulate(w.reindex(columns=self.cols).fillna(0.0), self.r, **kw)


def variance_clock_sma(p, r, n):
    """Session 7 "time dilation": a moving average whose look-back is the
    last `n` *average* days of variance, so it shortens when markets move."""
    out = pd.DataFrame(np.nan, p.index, p.columns)
    for c in p:
        x = r[c].to_numpy()
        q = p[c].to_numpy()
        v = np.nan_to_num(x) ** 2
        cv = np.concatenate([[0.0], np.cumsum(v)])
        cp = np.concatenate([[0.0], np.cumsum(np.nan_to_num(q))])
        first = int(np.argmax(~np.isnan(q)))
        res = np.full(len(q), np.nan)
        for t in range(first + 252, len(q)):
            budget = n * (cv[t + 1] - cv[first]) / (t + 1 - first)
            j = np.searchsorted(cv, cv[t + 1] - budget)
            j = min(max(j, first, t + 1 - 400), t + 1 - 20)
            res[t] = (cp[t + 1] - cp[j]) / (t + 1 - j)
        out[c] = res
    return out


def available(ctx, names, lb=126):
    """True where an asset has at least `lb` days of history."""
    return (ctx.r[names].notna().cumsum() >= lb).loc[ctx.dates]


def fill_cash(w):
    w = w.copy()
    w[CASH] = w.get(CASH, 0.0) + (1.0 - w.sum(axis=1)).clip(lower=0.0)
    return w


def port_vol(ctx, w, lb=63):
    """Ex-ante annual volatility of target weights from recent covariance."""
    names = [c for c in w.columns if c != CASH]
    X = ctx.R[:, [ctx.cols.index(c) for c in names]]
    W = w[names].to_numpy()
    out = np.empty(len(w))
    for i, t in enumerate(ctx.pos):
        out[i] = (X[max(0, t + 1 - lb):t + 1] @ W[i]).std(ddof=1) * np.sqrt(252)
    return pd.Series(out, w.index)


def vol_target(ctx, w, tgt, lb=63):
    """Scale risky weights down so ex-ante volatility is at most `tgt`."""
    if not tgt:
        return fill_cash(w)
    v = port_vol(ctx, w, lb).replace(0, np.nan)
    k = (tgt / v).clip(upper=1.0).fillna(1.0)
    w = w.copy()
    risky = [c for c in w.columns if c != CASH]
    w[risky] = w[risky].mul(k, axis=0)
    w[CASH] = 0.0
    return fill_cash(w)


def defensive_best(ctx, k=3, names="TIP DBC BIL IEF TLT LQD AGG GLD".split(), kind="sma273"):
    s = ctx.mom(kind)[names]
    out = pd.DataFrame(0.0, ctx.dates, ctx.cols)
    rk = s.rank(axis=1, ascending=False, method="first")
    bil = s[CASH].fillna(0.0)
    for c in names:
        if c != CASH:
            out[c] = ((rk[c] <= k) & (s[c] > bil)) / k
    out[CASH] = 1.0 - out.sum(axis=1)
    return out


warnings.filterwarnings("ignore", category=RuntimeWarning)
