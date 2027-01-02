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
    W = sum(E.weights(g) * (1 / len(genomes) if w is None else w[i]) for i, g in enumerate(genomes))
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
    from search import score
    out = []
    for W, P in zip(W_by_panel, panels):
        E = en.Engine(P)
        o = E.book(W.to_numpy())[1]
        out += [o[0], score(np.append(o, 0)[None])[0], o[1], o[2]]
    return dict(zip("sr score mdd ret sr0 score0 mdd0 ret0".split(), out))
