"""Family 3: momentum selection, then minimum-variance style weights."""
import itertools
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import blocks as B
import f2_risk as F2
import lib

GRID = list(itertools.product(
    ["div13", "multi9", "baa11", "core5"], ["3m", "6m", "13612U", "sma273", "12m"],
    [2, 3, 4, 5, 6], ["gmv", "erc"], [63, 126, 252], ["none", "pos", "DAA"],
    ["cash", "best3"], [0, .08, .10, .12],
))
NAMES = ["uni", "score_kind", "k", "wt", "lb", "filt", "defn", "vt"]
SMOOTH = 4


def run_chunk(key):
    ctx = CTX
    uni, sc, k, wt, lb = key
    names = B.UNIVERSES[uni]
    s = ctx.mom(sc)[names]
    sel = s.rank(axis=1, ascending=False, method="first") <= k
    b0 = F2.base(ctx, uni, wt, lb, sel)
    can = (ctx.mom("13612W")[["VWO", "AGG"]] > 0).mean(axis=1)
    rows, rets = [], []
    for filt in ("none", "pos", "DAA"):
        b = b0
        if filt == "pos":
            b = b0.where(s > 0, 0.0)
        elif filt == "DAA":
            b = b0.mul(can, axis=0)
        for defn in ("cash", "best3"):
            w = b.reindex(columns=ctx.cols).fillna(0.0)
            if defn == "best3":
                w = w.add(DEF.mul(1 - w.sum(axis=1), axis=0))
            for vt in (0, .08, .10, .12):
                x, turn = ctx.sim(F2.finish(ctx, w, vt, SMOOTH))
                rows.append({**dict(zip(NAMES, (*key, filt, defn, vt))),
                             **lib.score(x, ctx.rf),
                             "to": turn.loc[lib.SEL_START:].sum() / 14})
                rets.append(x.loc[lib.SEL_START:].to_numpy(np.float32))
    return rows, np.array(rets)


CTX = DEF = None
if __name__ == "__main__":
    CTX = B.Ctx()
    DEF = B.defensive_best(CTX)
    keys = list(dict.fromkeys(g[:5] for g in GRID))
    with ProcessPoolExecutor(4) as ex:
        F2.save(list(ex.map(run_chunk, keys)), "f3")
