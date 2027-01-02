"""How hard is the loop test? Same rules for strategies and averages drawn
at random, without any training. Reported as a group, never used to pick."""
import sys

import numpy as np
import pandas as pd

import candidates as c
import engine as en
import looptest as lt
from datasets import DS  # noqa: F401

M = lt.old()
rng = np.random.default_rng(99)
g = en.sample(int(sys.argv[1]), rng)
E = M.E
rows = []


def one(W):
    x = M.run(W)
    a, b, m = M.st(x), M.st(M.idx), M.st(M.mix)
    h = M.st(M.run(W, .003, 1))
    f = lambda q: (M.st(q[:"1989-12-31"])["sharpe"], M.st(q[lt.MID:])["sharpe"])
    hx, hy = f(x), f(M.idx)
    return dict(sharpe=a["sharpe"], ret=a["ret"], mdd=a["mdd"], r1=a["sharpe"] >= b["sharpe"] + .2 and a["sharpe"] > m["sharpe"],
                r2=a["mdd"] >= b["mdd"] / 2, r3=hx[0] > hy[0] and hx[1] > hy[1],
                r4=h["sharpe"] >= b["sharpe"] + .2 and h["sharpe"] > m["sharpe"], r5=lt.pvalue(x, M.idx, M.rf, 2000) < .04)


for label, sets in (("random single strategies", [g[[i]] for i in range(200)]),
                    ("averages of 40 random strategies", [g[rng.choice(len(g), 40, False)] for _ in range(60)]),
                    ("averages of 500 random strategies", [g[rng.choice(len(g), 500, False)] for _ in range(8)])):
    t = pd.DataFrame([one(c.committee(M.P, q)) for q in sets])
    t["all"] = t[["r1", "r2", "r3", "r4", "r5"]].all(axis=1)
    print(f"{label} ({len(t)}): Sharpe median {t.sharpe.median():.2f}, 10-90% {t.sharpe.quantile(.1):.2f} to {t.sharpe.quantile(.9):.2f},"
          f" return {t.ret.median():.3f}, drop {t.mdd.median():.2f}; pass", (t[["r1", "r2", "r3", "r4", "r5", "all"]].mean()).round(2).to_dict(), flush=True)
