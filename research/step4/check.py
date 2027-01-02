"""Checks of the engine: speed, agreement with the exact daily backtest,
no look-ahead (cutting the data must not change earlier decisions)."""
import sys
import time
import warnings

import numpy as np
import pandas as pd

import daily
import engine as en
import signals as s
from datasets import DS, load  # noqa: F401

warnings.filterwarnings("ignore")
P = pd.read_pickle("/home/user/s4/P_train_True.pkl")
E = en.Engine(P)
ds = load()
rng = np.random.default_rng(0)
for ext in (False, True):
    g = en.sample(4000, rng, ext)
    E.evaluate(g[:8])
    t = time.time()
    R = E.evaluate(g)
    print("extended" if ext else "plain", len(g), "strategies in %.1fs" % (time.time() - t),
          "median Sharpe %.2f  best %.2f" % (np.median(R[:, 0]), R[:, 0].max()), "NaN", np.isnan(R).sum())
    gap = []
    for q in g[:: len(g) // 40]:
        W = pd.DataFrame(E.weights(q), P.dates, P.roles)
        assert abs(W.sum(axis=1) - 1).max() < 1e-9
        if not ext:
            assert W.min().min() >= -1e-12
        x, _ = daily.backtest(W["2007-12-28":], ds.r, ds.rf)
        st = daily.stats(x["2008":], ds.rf)
        w = E.evaluate(q[None])[0]
        gap.append((st["sharpe"] - w[0], st["mdd"] - w[1], st["ret"] - w[2]))
    gap = np.array(gap)
    print("daily minus weekly: Sharpe mean %.3f worst %.3f | drop mean %.3f worst %.3f | return mean %.4f worst %.4f" % (
        gap[:, 0].mean(), np.abs(gap[:, 0]).max(), gap[:, 1].mean(), gap[:, 1].min(), gap[:, 2].mean(), np.abs(gap[:, 2]).max()))
print({k: v[:4].round(3) for k, v in E.benchmarks().items()})
cut = "2016-06-30"
d2 = DS("cut", ds.r[:cut], ds.rf[:cut], ds.macro[:cut])
Q = s.make_panel(d2, True, None, "2007-01-01")
n = len(Q.dates) - 1
k = [i for i, x in enumerate(s.SIG) if not x.startswith("ml_")]
print("look-ahead check, largest change: signals %.1e regimes %.1e fallback %.1e vol %.1e cov %.1e" % (
    np.abs(P.S[k][:, :n] - Q.S[k][:, :n]).max(), np.abs(P.G[:len(Q.G), :n] - Q.G[:, :n]).max(),
    np.abs(P.F[:, :n] - Q.F[:, :n]).max(), np.abs(P.vol[:n] - Q.vol[:n]).max(), np.abs(P.cov[:n] - Q.cov[:n]).max()))
