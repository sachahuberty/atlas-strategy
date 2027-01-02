"""Small changes that should not matter: half the members, other memory
for the online learning, everything decided one week late."""
import sys

import numpy as np
import pandas as pd

import candidates as c
import daily
import finalists as f
import looptest as lt
import round2
import round3
import round4
import round5
from datasets import DS, load  # noqa: F401

D = f.D
follow = c.follow_winners


def variant(k):
    rng = np.random.default_rng(k)
    H = lambda G: {n: g[rng.permutation(len(g))[: max(1, len(g) // 2)]] for n, g in G.items()}
    look, eta = {1: (104, 4.0), 2: (78, 2.0), 3: (156, 8.0)}[k]
    c.follow_winners = lambda P, g, *a: follow(P, g, look, eta)
    S = {}
    for m, n in ((round2, 2), (round3, 3), (round4, 4), (round5, 5)):
        S.update(m.strategies(H(pd.read_pickle(f"{D}round{n}_members.pkl"))))
    for n in ("defensive", "mix_of_4"):
        S["published " + n] = ("plain", lambda P, n=n: c.classic(P, n))
    for n, (kind, g) in pd.read_pickle(D + "round1_spec.pkl").items():
        h = g[rng.permutation(len(g))[: max(1, len(g) // 2)]]
        S[n] = (kind, lambda P, h=h: c.committee(P, h))
    return S


if __name__ == "__main__":
    k = int(sys.argv[1])
    ds = load()
    P = pd.read_pickle(D + "P_train_True.pkl")
    M, N = lt.old(), lt.Market(P, ds, "2008-01-01", "2021-12-31")
    S = f.all_strategies() if k == 0 else variant(k)
    lag = 5 if k == 0 else 0                       # 0 = one week late
    out = {n: (M.st(M.run(S[n][1](M.P), .001, lag)["1975":])["sharpe"], N.st(N.run(S[n][1](P), .001, lag))["sharpe"]) for n in f.FINAL}
    pd.DataFrame(out, ["test", "train"]).T.to_pickle(f"{D}shake{k}.pkl")
