"""Family 4: an equity sleeve switched by a regime signal into a
defensive sleeve, with a permanent hedge share and a volatility target."""
import itertools
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import blocks as B
import f2_risk as F2
import lib
import regimes

EQS = ["SPY", "QQQ", "SPYQQQ", "top1", "top2", "top3"]
DEFS = ["cash", "IEF", "best3", "best1", "goldbond", "trendhedge"]
HEDGE = [0.0, 0.2, 0.4]
VTS = [0, .10, .12, .15]
NAMES = ["eq", "signal", "defn", "hedge", "vt"]


def equity_sleeve(ctx, kind):
    w = pd.DataFrame(0.0, ctx.dates, ctx.cols)
    if kind in ("SPY", "QQQ"):
        w[kind] = 1.0
    elif kind == "SPYQQQ":
        w["SPY"] = w["QQQ"] = 0.5
    else:
        k = int(kind[-1])
        s = (ctx.mom("6m") + ctx.mom("12m"))[B.EQUITY]
        w[B.EQUITY] = (s.rank(axis=1, ascending=False, method="first") <= k) / k
    return w


def defensive_sleeve(ctx, kind):
    w = pd.DataFrame(0.0, ctx.dates, ctx.cols)
    if kind == "cash":
        w[B.CASH] = 1.0
    elif kind == "IEF":
        w["IEF"] = 1.0
    elif kind == "best3":
        return B.defensive_best(ctx, 3)
    elif kind == "best1":
        return B.defensive_best(ctx, 1, "BIL IEF TLT GLD".split(), "6m")
    elif kind == "goldbond":
        w["GLD"] = w["IEF"] = 0.5
    else:   # gold, 7-10y Treasuries and commodities, each only if trending
        t = ctx.trend("blend")[["GLD", "IEF", "DBC"]] / 3
        w[t.columns] = t
        w[B.CASH] = 1 - t.sum(axis=1)
    return w


def run_chunk(key):
    ctx = CTX
    eqk, sk = key
    s = SIG[sk]
    rows, rets = [], []
    for defn, hedge, vt in itertools.product(DEFS, HEDGE, VTS):
        D = DEFW[defn]
        risky = (1 - hedge) * s
        w = EQW[eqk].mul(risky, axis=0) + D.mul(1 - risky, axis=0)
        x, turn = ctx.sim(F2.finish(ctx, w, vt, 1))
        rows.append({**dict(zip(NAMES, (eqk, sk, defn, hedge, vt))),
                     **lib.score(x, ctx.rf), "to": turn.loc[lib.SEL_START:].sum() / 14})
        rets.append(x.loc[lib.SEL_START:].to_numpy(np.float32))
    return rows, np.array(rets)


CTX = SIG = EQW = DEFW = None
if __name__ == "__main__":
    CTX = B.Ctx()
    SIG = regimes.all_signals(CTX)
    tag = "_stress" if os.environ.get("ATLAS_STEP3_STRESS") == "1" else ""
    pd.to_pickle(SIG, f"/home/user/research/sig{tag}.pkl")
    EQW = {k: equity_sleeve(CTX, k) for k in EQS}
    DEFW = {k: defensive_sleeve(CTX, k) for k in DEFS}
    keys = list(itertools.product(EQS, SIG))
    with ProcessPoolExecutor(4) as ex:
        F2.save(list(ex.map(run_chunk, keys)), "f4")
