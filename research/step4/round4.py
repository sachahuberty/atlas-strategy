"""Round 4. New: crowds of strategies drawn at random (no training at all,
so nothing to overfit), and ways of combining sleeves: equal risk, own
trend, mean-variance, drawdown control from the book (ch. 8)."""
import numpy as np
import pandas as pd

import candidates as c
import engine as en
from datasets import DS, load  # noqa: F401
from evolve import FAM
from round2 import go

D = c.D


def members():
    G = pd.read_pickle(D + "round3_members.pkl")
    rng = np.random.default_rng(404)
    g = en.sample(6000, rng)
    U = lambda *f: np.isin(g[:, 0], [en.UNAMES.index(u) for k in f for u in FAM[k]])
    pick = lambda k, n=1000: g[k][rng.permutation(k.sum())[:n]]
    G["crowd"] = pick(np.ones(len(g), bool))
    G["crowd stocks"] = pick(U("stocks", "sectors"))
    G["crowd core"] = pick(U("core", "tech"))
    G["crowd short"] = en.sample(1300, rng, True)[:]
    G["crowd short"] = G["crowd short"][rng.permutation(len(G["crowd short"]))[:1000]]
    return G


def sleeve_returns(P, Ws):
    E = en.Engine(P, [(str(P.dates[0].date()), str(P.dates[-1].date()))])
    R = np.stack([E.book(W.to_numpy())[0] - P.rf for W in Ws], 1)
    return pd.DataFrame(R).shift(1)                 # known at the decision


def combine(P, Ws, how):
    R = sleeve_returns(P, Ws)
    T, M = R.shape
    a = np.full((T, M), 1 / M)
    sd = R.rolling(104, min_periods=26).std()
    if how == "equal risk":
        x = (1 / (sd + 1e-4)).to_numpy()
        a = np.where(np.isnan(x), 1 / M, x)
        a = a / a.sum(1, keepdims=True)
    elif how == "own trend":
        m = R.rolling(52, min_periods=26).mean().to_numpy()
        a = np.where(np.isnan(m) | (m > 0), 1.0, 0.0) / M
    elif how == "mean-variance":
        for t in range(60, T):
            x = R.iloc[max(0, t - 260):t].to_numpy()
            x = x[~np.isnan(x).any(1)]
            C = np.cov(x.T) + np.eye(M) * np.var(x) * .5
            mu = x.mean(0) * .5 + x.mean() * .5      # shrunk to the average
            w = np.maximum(np.linalg.solve(C, np.maximum(mu, 0) + 1e-6), 0)
            a[t] = w / w.sum() if w.sum() > 0 else 1 / M
    W = sum(w.to_numpy() * a[:, [i]] for i, w in enumerate(Ws))
    W[:, P.roles.index("CASH")] += 1 - a.sum(1)
    return pd.DataFrame(W, P.dates, P.roles)


def floor(P, W, cushion=.15, mult=4.0):
    """Constant-proportion insurance: exposure falls as the portfolio nears
    a floor set `cushion` below its peak."""
    E = en.Engine(P, [(str(P.dates[0].date()), str(P.dates[-1].date()))])
    w = W.to_numpy().copy()
    c0 = P.roles.index("CASH")
    nav = pk = 1.0
    r = np.where(np.arange(len(P.roles)) == c0, P.rf[:, None], P.fwd)
    out = np.zeros_like(w)
    for t in range(len(w)):
        e = min(1.0, max(0.0, mult * (nav / pk - (1 - cushion)) / (mult * cushion) * 1.25))
        x = w[t] * e
        x[c0] += 1 - x.sum()
        out[t] = x
        nav *= 1 + (x * r[t]).sum()
        pk = max(pk * (1 + P.rf[t]) ** .5, nav)
    return pd.DataFrame(out, P.dates, P.roles)


def strategies(G):
    C = lambda k: (lambda P: c.committee(P, G[k]))
    pub = lambda P: c.classic(P, "mix_of_4")
    S4 = lambda P: [C("stocks")(P), C("sectors")(P), C("ml")(P), pub(P), C("crowd")(P), c.follow_winners(P, G["stock rotation 400"])]
    S5 = lambda P: S4(P) + [C("short")(P)]
    six = lambda P: combine(P, S4(P), "equal")
    return {
        "crowd 1000, no training": ("plain", C("crowd")),
        "crowd 1000, stock rotation, no training": ("plain", C("crowd stocks")),
        "crowd 1000, core assets, no training": ("plain", C("crowd core")),
        "crowd 1000, short and borrowing, no training": ("extended", C("crowd short")),
        "six sleeves (ML), equal": ("plain", six),
        "six sleeves (ML), equal risk": ("plain", lambda P: combine(P, S4(P), "equal risk")),
        "six sleeves (ML), own trend": ("plain", lambda P: combine(P, S4(P), "own trend")),
        "six sleeves (ML), mean-variance": ("plain", lambda P: combine(P, S4(P), "mean-variance")),
        "crowd + published": ("plain", lambda P: .5 * C("crowd")(P) + .5 * pub(P)),
        "online stock rotation + published": ("plain", lambda P: .5 * c.follow_winners(P, G["stock rotation 400"]) + .5 * pub(P)),
        "online stock rotation + published + ML": ("plain", lambda P: (c.follow_winners(P, G["stock rotation 400"]) + pub(P) + C("ml")(P)) / 3),
        "six sleeves (ML), 10% risk": ("extended", lambda P: c.scale(P, six(P), .10)),
        "seven sleeves (ML) with short, 10% risk": ("extended", lambda P: c.scale(P, combine(P, S5(P), "equal"), .10)),
        "six sleeves (ML), 12% risk, floor": ("extended", lambda P: floor(P, c.scale(P, six(P), .12))),
        "crowd, 10% risk": ("extended", lambda P: c.scale(P, C("crowd")(P), .10)),
        "crowd + published, 10% risk": ("extended", lambda P: c.scale(P, .5 * C("crowd")(P) + .5 * pub(P), .10)),
        "online stock rotation, 10% risk": ("extended", lambda P: c.scale(P, c.follow_winners(P, G["stock rotation 400"]), .10)),
    }


if __name__ == "__main__":
    G = members()
    pd.to_pickle(G, D + "round4_members.pkl")
    go(strategies(G), 4)
