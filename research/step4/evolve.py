"""Guided search: starts from the best random strategies of each family and
improves them by changing or crossing building blocks (training years only).
Then scores every finalist by its neighbours: a good setting whose
neighbours are bad is luck, not skill. evolve.py <start file> <out> [ext]"""
import sys
import time
import warnings

import numpy as np

import engine as en
from search import D, engines, run

warnings.filterwarnings("ignore")
FAM = {"tech": ("two", "growth"), "core": ("core", "core_nocmd", "gem"), "sectors": ("sectors", "sect_only"),
       "wide": ("all", "broad", "stable", "no_real"), "stocks": ("stocks",)}
NG = len(en.GENES)
SZ = np.array([len(en.ALL[k]) for k in en.GENES])


def mutate(g, rng, n=1):
    g = g.copy()
    for _ in range(n):
        j = rng.integers(1, NG, len(g))
        g[np.arange(len(g)), j] = (rng.random(len(g)) * SZ[j]).astype(int)
    return g


def fix(g, ext, uni):
    p = en.GENES.index
    if not ext:
        g[:, p("lev")] = 0
        g[:, p("short")] = 0
    bad = ~np.isin(g[:, 0], uni)
    g[bad, 0] = uni[0]
    return en.canon(g)


def main(src, out, ext):
    z = np.load(f"{D}search_{src}.npz")
    G0, S0 = z["g"].astype(np.int64), z["sc"]
    Es = engines()
    rng = np.random.default_rng(5)
    res, tried = {}, 0
    t0 = time.time()
    for f, us in FAM.items():
        uni = [en.UNAMES.index(u) for u in us]
        k = np.isin(G0[:, 0], uni)
        g, sc = G0[k], S0[k]
        o = np.argsort(-sc)[:400]
        pop, ps = g[o], sc[o]
        seen = {x.tobytes() for x in pop}
        for gen in range(6):
            a = pop[rng.integers(0, len(pop), 3500)]
            b = pop[rng.integers(0, len(pop), 3500)]
            x = np.where(rng.random(a.shape) < .5, a, b)
            c = np.vstack([mutate(x, rng, 1), mutate(a[:1500], rng, 2)])
            c = fix(c, ext, uni)
            c = np.array([q for q in c if q.tobytes() not in seen])
            seen |= {q.tobytes() for q in c}
            _, _, s = run(Es, c, log=lambda *_: None)
            tried += len(c)
            pop, ps = np.vstack([pop, c]), np.append(ps, s)
            o = np.argsort(-ps)[:400]
            pop, ps = pop[o], ps[o]
        # neighbours: 24 single changes of each of the best 250
        top = pop[:250]
        nb = np.vstack([mutate(np.repeat(top[i:i + 1], 24, 0), rng, 1) for i in range(len(top))])
        if not ext:
            nb[:, en.GENES.index("lev")] = 0
            nb[:, en.GENES.index("short")] = 0
        ra, rb, s = run(Es, nb, log=lambda *_: None)
        tried += len(nb)
        near = s.reshape(-1, 24)
        A, B, own = run(Es, top, log=lambda *_: None)
        rob = np.median(near, 1)
        res[f] = dict(g=top, sc=own, near=rob, a=A, b=B)
        i = int(np.argmax(rob))
        print(f"{f}: best {ps[0]:.2f}, neighbours of the best {rob[0]:.2f}; most stable {own[i]:.2f}/{rob[i]:.2f}"
              f"  ({tried} tried, {time.time() - t0:.0f}s)\n   {en.describe(top[0])}\n   {en.describe(top[i])}", flush=True)
    import pandas as pd
    pd.to_pickle(dict(res=res, tried=tried), f"{D}evolve_{out}.pkl")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], len(sys.argv) > 3)
