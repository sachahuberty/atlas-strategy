"""Strategies as objects that give weekly weights on any panel, so that the
very same strategy runs in training, in the loop test and in the last test."""
from __future__ import annotations

import numpy as np
import pandas as pd

import classics as cl
import engine as en

D = "/home/user/s4/"


def committee(P, genomes, w=None):
    """Average weights of many settings."""
    E = en.Engine(P, [(str(P.dates[0].date()), str(P.dates[-1].date()))])
    g = np.asarray(genomes, np.int64)
    W = en.mean_weights(g, np.ones(len(g)) if w is None else np.asarray(w, float), *E.a)
    return pd.DataFrame(W, P.dates, P.roles)


def diverse(g, sc, n=40, same=6):
    """The best settings, with at most `same` sharing a main signal or a
    main regime, so that the average is not forty copies of one idea."""
    o, a, b, out = np.argsort(-sc), {}, {}, []
    for i in o:
        x, y = g[i, 1], g[i, en.GENES.index("g1")]
        if a.get(x, 0) < same and b.get(y, 0) < same * 2:
            a[x], b[y] = a.get(x, 0) + 1, b.get(y, 0) + 1
            out.append(i)
        if len(out) == n:
            break
    return g[out]


def classic(P, name):
    return cl.PLAIN[name](cl.Ctx(P))


def deep(P, files):
    """Average of the stored network weights for this panel."""
    o = pd.read_pickle(files)
    w = sum(x[0] for x in o.values()) / len(o)
    w = w.reindex(P.dates)
    c = P.roles.index("CASH")
    w.loc[w.isna().any(axis=1)] = np.eye(len(P.roles))[c]
    return w[P.roles]


def train_stats(W_by_panel, panels):
    """Training results on the two training sets."""
    out = []
    import daily
    import signals as s
    from datasets import load
    ds = load()
    for W, P, tw in zip(W_by_panel, panels, (True, False)):
        r = ds.r if tw else s.remove_tailwind(ds.r, ds.rf)
        x = daily.backtest(W["2007-12-20":], r, ds.rf)[0]["2008":"2021"]
        a = daily.stats(x, ds.rf)
        b = np.array([daily.stats(x[i:j], ds.rf)["sharpe"] for i, j in s.BLOCKS])
        out += [a["sharpe"], b.mean() - .5 * b.std(), a["mdd"], a["ret"]]
    return dict(zip("sr score mdd ret sr0 score0 mdd0 ret0".split(), out))


def scale(P, W, target=.12, maxlev=2.0):
    """Borrow (or hold cash) so that expected volatility stays at target."""
    w = W.to_numpy().copy()
    c = P.roles.index("CASH")
    x = w.copy()
    x[:, c] = 0
    v = np.sqrt(np.einsum("ti,tij,tj->t", x, P.cov, x))
    # slow estimate: the average of now and the past year
    v = pd.Series(v).rolling(52, min_periods=1).mean().to_numpy() * .5 + v * .5
    x *= np.minimum(maxlev, target / np.maximum(v, 1e-4))[:, None]
    x[:, c] = 1 - x.sum(1)
    return pd.DataFrame(x, P.dates, P.roles)


def tsmom(P, target=.10, long_only=False):
    """Moskowitz, Ooi, Pedersen 2012: long what rose over 12 months, short
    what fell, each position at the same risk."""
    import signals as s
    m = P.S[s.SIG.index("mom12")]
    w = np.sign(m) / P.vol * P.avail
    if long_only:
        w = np.maximum(w, 0)
    n = np.maximum(P.avail.sum(1, keepdims=True), 1)
    w = w * .10 / n * 2
    w[:, P.roles.index("CASH")] = 0
    W = pd.DataFrame(w, P.dates, P.roles)
    W["CASH"] = 1 - W.sum(axis=1)
    return scale(P, W, target, 1.5)


def follow_winners(P, genomes, look=104, eta=4.0):
    """Online learning: every week, more weight to the strategies with the
    best Sharpe over the last two years (exponential weights)."""
    E = en.Engine(P, [(str(P.dates[0].date()), str(P.dates[-1].date()))])
    g = np.asarray(genomes, np.int64)
    R = pd.DataFrame(E.returns(g).T - P.rf[:, None], P.dates)
    past = R.shift(1)                       # the return of week t is known at t+1
    sh = (past.rolling(look, min_periods=52).mean() / past.rolling(look, min_periods=52).std() * 52 ** .5).fillna(0.0)
    a = np.exp(eta * sh.sub(sh.max(axis=1), axis=0)).to_numpy()
    a = a / a.sum(1, keepdims=True)
    W = np.zeros((len(P.dates), len(P.roles)))
    for i, q in enumerate(g):
        W += a[:, [i]] * E.weights(q)
    return pd.DataFrame(W, P.dates, P.roles)


def fixed_mix(P):
    return pd.DataFrame(en.tables(P)[2], P.dates, P.roles)
