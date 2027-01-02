"""The loop test (US 1973-2006), with the pass mark of the protocol and a
register of every strategy ever sent to it."""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
from numba import njit

import daily
import engine as en
from datasets import DS, load  # noqa: F401
from search import D

REG = D + "register.json"
START, END, MID = "1973-01-01", "2006-12-29", "1990-01-01"


@njit(cache=True)
def _boot(a, b, n, L, seed):
    """Circular block bootstrap of the Sharpe difference (weekly)."""
    np.random.seed(seed)
    T = len(a)
    out = np.zeros(n)
    for k in range(n):
        sa = sb = qa = qb = 0.0
        t = 0
        while t < T:
            s = np.random.randint(0, T)
            for i in range(L):
                if t >= T:
                    break
                x, y = a[(s + i) % T], b[(s + i) % T]
                sa += x; sb += y; qa += x * x; qb += y * y
                t += 1
        ma, mb = sa / T, sb / T
        out[k] = ma / np.sqrt(qa / T - ma * ma) - mb / np.sqrt(qb / T - mb * mb)
    return out


def pvalue(x, y, rf, n=20000, L=26):
    """One-sided: chance of a Sharpe gain this large if the true gain is 0."""
    w = lambda q: ((1 + q).resample("W-FRI").prod() - 1).to_numpy()
    a, b, c = w(x), w(y), w(rf.reindex(x.index))
    a, b = a - c, b - c
    d = a.mean() / a.std() - b.mean() / b.std()
    bs = _boot(a, b, n, L, 7)
    return float(((bs - bs.mean()) >= d).mean())


class Market:
    """Panel, daily data and the two references over a test window."""

    def __init__(self, P, ds, start, end):
        self.P, self.ds, self.start, self.end = P, ds, start, end
        self.E = en.Engine(P, [(start, end)])
        fx = pd.DataFrame(self.E.fx, P.dates, P.roles)
        self.mix = self.run(fx)
        self.idx = ds.r["EQ"].loc[start:end].fillna(0.0)
        self.rf = ds.rf

    def run(self, W, cost=.001, lag=0):
        W = W.loc[: self.end]
        k = max(0, W.index.searchsorted(pd.Timestamp(self.start)) - 1)
        x, tu = daily.backtest(W.iloc[k:], self.ds.r.loc[: self.end], self.ds.rf, cost, lag)
        self.turn = tu.loc[self.start:].mean() * 252
        return x.loc[self.start: self.end]

    def st(self, x):
        return daily.stats(x, self.rf)


_old = None


def old():
    global _old
    if _old is None:
        ds = load()
        _old = Market(pd.read_pickle(D + "P_old.pkl"), ds, START, END)
    return _old


def loop_test(name, W, kind="plain", start=START, note="", register=True) -> dict:
    """`W`: weekly target weights on the old panel."""
    M = old()
    x = M.run(W).loc[start:]
    y, f = M.idx.loc[start:], M.mix.loc[start:]
    a, b, c = M.st(x), M.st(y), M.st(f)
    hard = M.run(W, .003, 1).loc[start:]
    h = lambda q: (M.st(q[:"1989-12-31"])["sharpe"], M.st(q[MID:])["sharpe"])
    hx, hy, hf = h(x), h(y), h(f)
    M.run(W)
    res = dict(name=name, kind=kind, start=start, note=note, sharpe=a["sharpe"], ret=a["ret"], vol=a["vol"], mdd=a["mdd"],
               idx=b["sharpe"], idx_ret=b["ret"], idx_mdd=b["mdd"], mix=c["sharpe"], mix_mdd=c["mdd"],
               h1=hx[0], h2=hx[1], idx_h1=hy[0], idx_h2=hy[1], mix_h1=hf[0], mix_h2=hf[1],
               hard=M.st(hard)["sharpe"], hard_mdd=M.st(hard)["mdd"], turn=M.turn, p=pvalue(x, y, M.rf), p_mix=pvalue(x, f, M.rf))
    res["r1"] = res["sharpe"] >= res["idx"] + .2 and res["sharpe"] > res["mix"]
    res["r2"] = res["mdd"] >= res["idx_mdd"] / 2 and res["mdd"] >= -.25
    res["r3"] = res["h1"] > res["idx_h1"] and res["h2"] > res["idx_h2"]
    res["r4"] = res["hard"] >= res["idx"] + .2 and res["hard"] > res["mix"]
    res = {k: (bool(v) if isinstance(v, (bool, np.bool_)) else float(v) if isinstance(v, (float, np.floating)) else v) for k, v in res.items()}
    if register:
        R = json.load(open(REG)) if os.path.exists(REG) else []
        R = [q for q in R if q["name"] != name] + [res]
        json.dump(R, open(REG, "w"), indent=1)
    return res


def table() -> pd.DataFrame:
    """Every strategy ever tested, with the correction for their number."""
    t = pd.DataFrame(json.load(open(REG)))
    o = t.p.sort_values()
    m = len(o)
    ok = o <= .10 * (np.arange(m) + 1) / m
    cut = o[ok].max() if ok.any() else -1.0
    t["r5"] = t.p <= cut
    t["passes"] = t[["r1", "r2", "r3", "r4", "r5"]].all(axis=1)
    return t


def show(t):
    c = ["name", "sharpe", "idx", "mix", "ret", "idx_ret", "vol", "mdd", "idx_mdd", "h1", "h2", "mix_h1", "mix_h2", "hard", "turn", "p", "p_mix", "r1", "r2", "r3", "r4", "r5", "passes"]
    q = t[c].copy()
    for k in c[1:17]:
        q[k] = q[k].map(lambda v: f"{v:.2f}" if k not in ("p", "p_mix", "ret", "idx_ret", "vol", "mdd", "idx_mdd") else f"{v:.3f}")
    for k in c[17:]:
        q[k] = q[k].map({True: "y", False: "-"})
    return q.to_string(index=False)
