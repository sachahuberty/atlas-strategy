"""Round 3. Learned so far: what holds is broad averaging, rotation among
stock groups, forecasts and published rules together. New: month-end
flows, and averages of very different sleeves."""
import numpy as np
import pandas as pd

import candidates as c
import engine as en
import flows
import signals as s
from datasets import DS, load  # noqa: F401
from evolve import FAM
from round2 import LAB, best, go, pool

D = c.D
ds = load()


def members():
    G = pd.read_pickle(D + "round2_members.pkl")
    g, q = pool("random2")
    x, qx = pool("ext1")
    i1 = np.array([k in ("lowvol", "noskew", "lowcorr") for k in en.ALL["s1"]])
    ec = np.array([k in ("gtt", "claims", "credit", "curve", "gtt_calm") for k in s.REG])
    st = np.isin(g[:, 0], [en.UNAMES.index(u) for u in FAM["stocks"] + FAM["sectors"]])
    G["defensive signals"] = best(g, q, 300, i1[g[:, 1]])
    G["economy regimes"] = best(g, q, 300, ec[g[:, LAB("g1")]])
    G["monthly"] = best(g, q, 300, g[:, LAB("every")] == 1)
    G["stock rotation 400"] = best(g, q, 400, st)
    G["short 400"] = best(x, qx, 400, x[:, LAB("short")] > 0)
    return G


def timing(P, regime):
    """Stocks while the regime is on, cash otherwise."""
    g = P.G[s.REG.index(regime)]
    W = pd.DataFrame(0.0, P.dates, P.roles)
    W["EQ"], W["CASH"] = g, 1 - g
    return W


def days(P):
    return P.extra["prices"].index


def daily_mix(parts, w=None):
    """Average of weekly and daily weight tables."""
    idx = sorted(set().union(*[p.index for p in parts]))
    w = w or [1 / len(parts)] * len(parts)
    return sum(p.reindex(idx, method="ffill").bfill() * a for p, a in zip(parts, w))


def strategies(G):
    C = lambda k: (lambda P: c.committee(P, G[k]))
    cal = lambda P, r="trend200", on=8: flows.overlay(timing(P, r), days(P), 4, 3, 1.0, 0, on, 1.0)
    pub = lambda P: c.classic(P, "mix_of_4")
    online = lambda P: c.follow_winners(P, G["top400"])
    grand = lambda P: daily_mix([C("stocks")(P), C("sectors")(P), C("ml")(P), pub(P), online(P), cal(P)])
    return {
        "calendar: trend or month-end": ("plain", lambda P: cal(P, "trend200", 0)),
        "calendar: trend or month-end, bonds month-end": ("plain", cal),
        "calendar: growth-trend or month-end, bonds": ("plain", lambda P: cal(P, "gtt")),
        "stocks 300 + month-end": ("plain", lambda P: flows.overlay(C("stocks")(P), days(P), 4, 3, .5, 0, 4)),
        "stocks + sectors + ML": ("plain", lambda P: (C("stocks")(P) + C("sectors")(P) + C("ml")(P)) / 3),
        "stocks + ML + published + calendar": ("plain", lambda P: daily_mix([C("stocks")(P), C("ml")(P), pub(P), cal(P)])),
        "grand average (6 sleeves, ML)": ("plain", grand),
        "online learning, stock rotation": ("plain", lambda P: c.follow_winners(P, G["stock rotation 400"])),
        "online learning, ML members": ("plain", lambda P: c.follow_winners(P, G["ml"])),
        "published defensive + mix of 4": ("plain", lambda P: (c.classic(P, "defensive") + pub(P)) / 2),
        "committee 300, defensive signals": ("plain", C("defensive signals")),
        "committee 300, economy regimes": ("plain", C("economy regimes")),
        "committee 300, monthly": ("plain", C("monthly")),
        "online learning, short": ("extended", lambda P: c.follow_winners(P, G["short 400"])),
        "stocks + ML + published + short": ("extended", lambda P: (C("stocks")(P) + C("ml")(P) + pub(P) + C("short")(P)) / 4),
        "grand average (ML), 10% risk": ("extended", lambda P: risk(P, grand(P), .10)),
        "grand average (ML), 13% risk": ("extended", lambda P: risk(P, grand(P), .13)),
        "online learning, 12% risk": ("extended", lambda P: c.scale(P, online(P), .12)),
        "stocks 300, 12% risk": ("extended", lambda P: c.scale(P, C("stocks")(P), .12)),
    }


def risk(P, W, target, maxlev=2.0):
    """`scale` for daily tables: leverage set weekly."""
    w = W.reindex(P.dates, method="ffill").bfill()
    a = c.scale(P, w, target, maxlev)
    c0 = P.roles.index("CASH")
    lev = (1 - a.iloc[:, c0]) / (1 - w.iloc[:, c0]).clip(lower=1e-6)
    x = W.mul(lev.reindex(W.index, method="ffill").bfill(), axis=0)
    x["CASH"] = 0.0
    x["CASH"] = 1 - x.sum(axis=1)
    return x


if __name__ == "__main__":
    G = members()
    pd.to_pickle(G, D + "round3_members.pkl")
    go(strategies(G), 3)
