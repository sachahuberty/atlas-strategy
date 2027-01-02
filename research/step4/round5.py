"""Round 5. Nested validation over 48 years says: no way of choosing
strategies beats averaging many of them. So these mixes contain nothing
chosen on results: random crowds, published rules, and models that only
learn from the past as they go."""
import numpy as np
import pandas as pd

import candidates as c
import engine as en
from datasets import DS  # noqa: F401
from evolve import FAM
from round2 import go

D = c.D


def members():
    G = pd.read_pickle(D + "round4_members.pkl")
    rng = np.random.default_rng(505)
    g = en.sample(9000, rng)
    ml = np.array([q.startswith("ml_") for q in en.ALL["s1"]])[g[:, 1]]
    st = np.isin(g[:, 0], [en.UNAMES.index(u) for k in ("stocks", "sectors") for u in FAM[k]])
    G["crowd ML"] = g[ml][:1000]
    G["crowd stocks 400"] = g[st & ~ml][:400]
    return G


def strategies(G):
    C = lambda k: (lambda P: c.committee(P, G[k]))
    pub = lambda P: (c.classic(P, "mix_of_4") + c.classic(P, "defensive")) / 2
    onl = lambda P: c.follow_winners(P, G["crowd stocks 400"])
    nh = lambda P: (C("crowd stocks")(P) + C("crowd ML")(P) + pub(P) + onl(P)) / 4
    return {
        "crowd 1000, forecasts (ML), no training": ("plain", C("crowd ML")),
        "online learning on a random crowd, stock rotation": ("plain", onl),
        "nothing chosen: crowd + ML + published + online": ("plain", nh),
        "nothing chosen: same, 10% risk": ("extended", lambda P: c.scale(P, nh(P), .10)),
        "nothing chosen: same, 12% risk": ("extended", lambda P: c.scale(P, nh(P), .12)),
    }


if __name__ == "__main__":
    G = members()
    pd.to_pickle(G, D + "round5_members.pkl")
    go(strategies(G), 5)
