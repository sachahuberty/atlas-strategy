"""A neural network that chooses the weights itself: trained to maximise
the portfolio's Sharpe ratio after costs, not to forecast returns.

The same small network reads every asset's signals and the market regimes,
and outputs a score; weights are a softmax of the scores, tilted to
low-volatility assets. Refitted once a year on the past only.
deep.py <phase> where phase = train or old."""
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import signals as s

warnings.filterwarnings("ignore")
D = "/home/user/s4/"
COST = .001


def inputs(P):
    k = [i for i, x in enumerate(s.SIG) if not x.startswith("ml_")]
    X = np.moveaxis(P.S[k], 0, 2)                       # T x N x K
    T, N, _ = X.shape
    grp = np.array([[c in s.STOCKS, c in ("LTB", "MTB", "STB", "CORP", "TIPS"), c in ("GOLD", "CMDTY"), c == "CASH"] for c in P.roles], float)
    G = np.repeat(P.G[1:-1].T[:, None, :], N, 1) - .5
    lv = np.log(P.vol)[:, :, None] + 2
    # regimes act through each group: stocks, bonds, real assets
    GG = np.concatenate([G[..., :] * grp[None, :, [j]] for j in (0, 1)], 2)
    X = np.concatenate([X / 1.5, np.repeat(grp[None], T, 0), lv, GG], 2).astype(np.float32)
    ok = P.avail.copy()
    ok[:, P.roles.index("CASH")] = True
    fwd = P.fwd.copy()
    fwd[:, P.roles.index("CASH")] = P.rf
    vol = P.vol.copy()
    vol[:, P.roles.index("CASH")] = np.median(vol[:, P.roles.index("MTB")])
    return X, ok, fwd.astype(np.float32), P.rf.astype(np.float32), np.log(vol).astype(np.float32)


def train(X, ok, fwd, rf, lv, hidden, l2, seed, steps):
    import tensorflow as tf
    tf.random.set_seed(seed)
    rng = np.random.default_rng(seed)
    K = X.shape[2]
    W1 = tf.Variable(rng.normal(0, .3 / K ** .5, (K, hidden)).astype(np.float32))
    b1 = tf.Variable(np.zeros(hidden, np.float32))
    W2 = tf.Variable(rng.normal(0, .3, (hidden, 1)).astype(np.float32))
    v = [W1, b1, W2]
    m = tf.constant(np.where(ok, 0, -1e9).astype(np.float32) - lv)
    xc, f, r0 = tf.constant(X), tf.constant(fwd), tf.constant(rf)
    opt = tf.keras.optimizers.Adam(5e-3)

    @tf.function
    def step(drop):
        with tf.GradientTape() as g:
            h = tf.tanh(tf.tensordot(xc * drop, W1, 1) + b1)
            w = tf.nn.softmax(3 * tf.tensordot(h, W2, 1)[..., 0] + m, axis=1)
            tu = tf.reduce_sum(tf.abs(w[1:] - w[:-1]), 1) / 2
            p = tf.reduce_sum(w * f, 1)[1:] - COST * tu - r0[1:]
            sh = tf.reduce_mean(p) / (tf.math.reduce_std(p) + 1e-6) * 7.2
            loss = -sh + l2 * (tf.reduce_sum(W1 ** 2) + tf.reduce_sum(W2 ** 2))
        opt.apply_gradients(zip(g.gradient(loss, v), v))
        return sh
    for _ in range(steps):
        drop = (rng.random((1, 1, K)) > .3).astype(np.float32) / .7
        sh = step(tf.constant(drop))
    return [q.numpy() for q in v], float(sh)


def apply(v, X, ok, lv):
    h = np.tanh(X @ v[0] + v[1])
    z = 3 * (h @ v[2])[..., 0] + np.where(ok, 0, -1e9) - lv
    z -= z.max(1, keepdims=True)
    w = np.exp(z)
    return w / w.sum(1, keepdims=True)


def one(a):
    path, year, kw = a
    P = pd.read_pickle(path)
    X, ok, fwd, rf, lv = inputs(P)
    d = P.dates
    t0 = pd.Timestamp(f"{year}-01-01")
    k = np.where((d < t0) & (d >= t0 - pd.DateOffset(years=15)))[0][:-1]   # last week not yet known
    te = np.where((d >= t0) & (d < t0 + pd.DateOffset(years=1)))[0]
    w = np.zeros((len(te), len(P.roles)))
    ins = []
    for q in range(3):
        v, _ = train(X[k], ok[k], fwd[k], rf[k], lv[k], seed=q, steps=250, **kw)
        w += apply(v, X[te], ok[te], lv[te]) / 3
        y = (apply(v, X[k], ok[k], lv[k]) * fwd[k]).sum(1) - rf[k]
        ins.append(y.mean() / y.std() * 7.2)
    return year, kw["l2"], kw["hidden"], pd.DataFrame(w, d[te], P.roles), np.mean(ins)


GRID = [dict(hidden=8, l2=.003), dict(hidden=8, l2=.03), dict(hidden=32, l2=.003), dict(hidden=8, l2=.1)]
CHOSEN = []

if __name__ == "__main__":
    os.environ["TF_NUM_INTRAOP_THREADS"] = os.environ["TF_NUM_INTEROP_THREADS"] = "1"
    ph = sys.argv[1]
    t0 = time.time()
    out = {}
    sets = [("P_old.pkl", range(1975, 2007), [GRID[i] for i in CHOSEN])] if ph == "old" else [
        (f"P_train_{t}.pkl", range(2009, 2022), GRID) for t in (True, False)]
    jobs = [(D + p, y, kw) for p, ys, g in sets for kw in g for y in ys]
    with ProcessPoolExecutor(4) as ex:
        for (p, y, kw), r in zip(jobs, ex.map(one, jobs)):
            out.setdefault((p.split("/")[-1], kw["hidden"], kw["l2"]), []).append((r[3], r[4]))
    res = {k: (pd.concat([a for a, _ in v]), np.mean([b for _, b in v])) for k, v in out.items()}
    import engine as en
    for k, (w, ins) in res.items():
        P = pd.read_pickle(D + k[0])
        per = [(str(w.index[0].date()), str(w.index[-1].date()))] + ([] if ph == "old" else s.BLOCKS[1:])
        E = en.Engine(P, per)
        W = w.reindex(P.dates).fillna(0.0)
        W.loc[:w.index[0]].iloc[:-1, P.roles.index("CASH")] = 1.0
        b = E.benchmarks()
        o = E.book(W)[1].reshape(-1, 4)
        print(k, "Sharpe on its own past %.2f, next year %.2f (S&P %.2f, mix %.2f), drop %.2f, blocks" % (
            ins, o[0, 0], b["S&P 500"][0], b["fixed mix"][0], o[0, 1]), o[1:, 0].round(2), round(time.time() - t0), flush=True)
    pd.to_pickle(res, f"{D}deep_{ph}.pkl")
