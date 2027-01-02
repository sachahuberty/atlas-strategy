"""Choosing building blocks instead of strategies. One strategy's Sharpe is
mostly noise; the average over thousands that share a building block is
not. A simple model learns what each block brings, and picks strategies by
its forecast. Judged by leaving one of eight blocks out."""
import sys

import numpy as np
import pandas as pd

import engine as en
from nested8 import Eo, Es, sh, table

NG = len(en.GENES)


def onehot(g):
    X = []
    for j, k in enumerate(en.GENES):
        n = len(en.ALL[k])
        if g[:, j].max() > 0:
            X.append(np.eye(n, dtype=np.float32)[g[:, j]])
    return np.hstack(X)


def ridge(X, y, a=200.0):
    X = np.hstack([X, np.ones((len(X), 1), np.float32)])
    A = X.T @ X + a * np.eye(X.shape[1])
    return np.linalg.solve(A, X.T @ y), X


def lgbm(g, y, leaves=16, n=200):
    from lightgbm import LGBMRegressor
    m = LGBMRegressor(n_estimators=n, num_leaves=leaves, learning_rate=.05, min_child_samples=500, subsample=.5, subsample_freq=1,
                      colsample_bytree=.5, n_jobs=4, verbose=-1, random_state=0)
    return m.fit(g, y, categorical_feature=list(range(NG)))


def predictions(g, Z, k, kind):
    """Forecast quality of every strategy from the blocks in `k`."""
    if kind == "raw":
        return Z[:, k].mean(1)
    f = (lambda q: q.mean(1)) if "mean" in kind else (lambda q: q.mean(1) - .5 * q.std(1))
    y = f(Z[:, k])
    if kind.startswith("additive"):
        b, X = ridge(onehot(g), y)
        return X @ b
    return lgbm(g, y).predict(g)


if __name__ == "__main__":
    g, B = table(sys.argv[1].split(","))
    Z = B - B.mean(0)
    rng = np.random.default_rng(1)
    nm = ["73-81", "82-89", "90-97", "98-06", "08-10", "11-14", "15-18", "19-21"]
    rows = {}
    for kind in ("random", "additive mean", "additive stable", "trees mean", "trees stable"):
        v = {n: [] for n in (100, 600)}
        for h in range(8):
            k = [i for i in range(8) if i != h]
            o = rng.permutation(len(g)) if kind == "random" else np.argsort(-predictions(g, Z, k, kind))
            E, j = (Eo, h) if h < 4 else (Es[0], h - 4)
            a, b = E.bl[1:][j]
            R = (E.returns(g[o[:600]]) - E.P.rf)[:, a:b]
            for n in v:
                v[n].append(sh(R[:n].mean(0)))
        for n in v:
            rows[f"{kind}, {n}"] = v[n]
        t = pd.DataFrame({f"{kind}, {n}": v[n] for n in v}, nm).T
        t["mean"] = t.mean(axis=1)
        print(t.round(2).to_string(header=kind == "random"), flush=True)
    # what each building block brings, over the eight blocks
    out = []
    for j, kname in enumerate(en.GENES):
        for i, val in enumerate(en.ALL[kname]):
            m = g[:, j] == i
            if 200 < m.sum() < len(g):
                e = Z[m].mean(0)
                out.append((kname, val, m.sum(), e.mean(), e.mean() / (e.std(ddof=1) / 8 ** .5), (e > 0).sum(), *e.round(2)))
    t = pd.DataFrame(out, columns=["gene", "value", "n", "effect", "t", "good blocks", *nm]).sort_values("t", ascending=False)
    t.to_pickle("/home/user/s4/effects.pkl")
    print(t[(t.t.abs() > 2.2) & (t["good blocks"].isin((0, 1, 7, 8)))].round(3).to_string(index=False))
