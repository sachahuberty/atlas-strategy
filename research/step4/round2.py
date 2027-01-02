"""Round 2. Learned from round 1 and nested validation: fine-tuned
settings collapse, large averages hold. Members: the best 300-500 random
settings by their WORST training block."""
import sys

import numpy as np
import pandas as pd

import candidates as c
import engine as en
import looptest as lt
from datasets import DS  # noqa: F401
from evolve import FAM

D = c.D
LAB = en.GENES.index


def pool(name, crit=True):
    z = np.load(f"{D}search_{name}.npz")
    a, b = z["a"][:, [4, 8, 12, 16]], z["b"][:, [4, 8, 12, 16]]
    return z["g"].astype(np.int64), np.minimum(a.min(1), b.min(1))


def best(g, s, n, k=None):
    if k is not None:
        g, s = g[k], s[k]
    return g[np.argsort(-s)[:n]]


def build():
    g, s = pool("random2")
    x, sx = pool("ext1")
    ml = np.array([q.startswith("ml_") for q in en.ALL["s1"]])
    sh = x[:, LAB("short")] > 0
    G = {"all": best(g, s, 500), "ml": best(g, s, 300, ml[g[:, 1]]), "short": best(x, sx, 300, sh),
         "short+borrow": best(x, sx, 300, sh & (x[:, LAB("lev")] > 0))}
    for f, us in FAM.items():
        G[f] = best(g, s, 300, np.isin(g[:, 0], [en.UNAMES.index(u) for u in us]))
    G["random400"] = g[np.random.default_rng(3).choice(len(g), 400, False)]
    G["top400"] = best(g, s, 400)
    return G


def strategies(G):
    """name -> (class, function of a panel)."""
    C = lambda k: lambda P: c.committee(P, G[k])
    fam = lambda P: sum(c.committee(P, G[f]) for f in FAM) / len(FAM)
    trio = lambda P: (C("ml")(P) + c.classic(P, "mix_of_4") + C("all")(P)) / 3
    trio_s = lambda P: (C("ml")(P) + c.classic(P, "mix_of_4") + C("short")(P)) / 3
    return {
        "committee 500": ("plain", C("all")),
        **{f"committee 300, {f}": ("plain", C(f)) for f in FAM},
        "average of five families": ("plain", fam),
        "committee 300, forecasts (ML)": ("plain", C("ml")),
        "online learning, 400 unselected": ("plain", lambda P: c.follow_winners(P, G["random400"])),
        "online learning, 400 selected": ("plain", lambda P: c.follow_winners(P, G["top400"])),
        "committee 500 + fixed mix": ("plain", lambda P: .5 * C("all")(P) + .5 * c.fixed_mix(P)),
        "ML + published + committee": ("plain", trio),
        "committee 300, short": ("extended", C("short")),
        "committee 300, short + borrowing": ("extended", C("short+borrow")),
        "time-series momentum long/short": ("extended", c.tsmom),
        "ML + published + short": ("extended", trio_s),
        "ML + published + committee, 12% risk": ("extended", lambda P: c.scale(P, trio(P))),
        "ML + published + short, 12% risk": ("extended", lambda P: c.scale(P, trio_s(P))),
        "committee ML, 12% risk": ("extended", lambda P: c.scale(P, C("ml")(P))),
    }


def go(S, rnd, log=print, start=None):
    PT = [pd.read_pickle(f"{D}P_train_{t}.pkl") for t in (True, False)]
    PO = lt.old().P
    bar = [lt.en.Engine(P).benchmarks() for P in PT]
    lim = [max(v[0] for v in b.values()) for b in bar]
    rows = []
    for n, (kind, f) in S.items():
        tr = c.train_stats([f(P) for P in PT], PT)
        ok = tr["sr"] > lim[0] and tr["sr0"] > lim[1]
        rows.append(dict(name=n, **tr, sent=ok))
        if ok:
            lt.loop_test(n, f(PO), kind, "1975-01-01" if "ML" in n or "forecast" in n else lt.START, f"round {rnd}")
    t = pd.DataFrame(rows).set_index("name")
    t.to_pickle(f"{D}round{rnd}_train.pkl")
    pd.set_option("display.width", 260)
    log(t.round(2).to_string())
    q = lt.table()
    log(lt.show(q[q.note.str.startswith(f"round {rnd}")]))
    log("sent in total:", len(q), "pass:", list(q[q.passes].name))


if __name__ == "__main__":
    G = build()
    pd.to_pickle(G, D + "round2_members.pkl")
    go(strategies(G), 2)
