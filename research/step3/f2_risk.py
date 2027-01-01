"""Family 2: risk-based weights x trend filter x volatility target."""
import itertools
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import blocks as B
import lib

GRID = list(itertools.product(
    B.UNIVERSES, ["eq", "iv", "erc", "gmv", "hrp"], [63, 126, 252],
    ["none", "sma200", "vsma", "12m", "blend", "blend_slow", "chan"],
    ["cash", "renorm"], [0, .06, .08, .10, .12], [1, 4],
))
GRID = [g for g in GRID if not (g[1] == "eq" and g[2] != 63)
        and not (g[3] == "none" and g[4] == "renorm")]
NAMES = ["uni", "wt", "lb", "trend", "off", "vt", "smooth"]


def base(ctx, uni, wt, lb, sel=None):
    """Weights at each date; `sel` restricts to the selected assets."""
    names = B.UNIVERSES[uni]
    ok = B.available(ctx, names).to_numpy()
    if sel is not None:
        ok = ok & sel[names].to_numpy()
    cov = ctx.cov(names, lb)
    W = np.zeros(ok.shape)
    for i, S in enumerate(cov):
        ix = np.flatnonzero(ok[i])
        if len(ix) == 0:
            continue
        if wt == "eq" or len(ix) == 1:
            w = np.full(len(ix), 1 / len(ix))
        else:
            s = S[np.ix_(ix, ix)]
            s = s / np.trace(s) * len(ix)
            if wt == "iv":
                w = 1 / np.sqrt(np.diag(s))
                w /= w.sum()
            elif wt == "erc":
                w = B.erc(s)
            elif wt == "gmv":
                w = B.gmv(s)
            else:
                w = B.hrp(s)
        W[i, ix] = w
    return pd.DataFrame(W, ctx.dates, names)


def finish(ctx, w, vt, smooth):
    w = B.vol_target(ctx, w, vt)
    return w.rolling(smooth, min_periods=1).mean() if smooth > 1 else w


def run_chunk(key):
    uni, wt, lb = key
    ctx = CTX
    rows, rets = [], []
    b = base(ctx, uni, wt, lb)
    for (_, _, _, tr, off, vt, sm) in [g for g in GRID if g[:3] == key]:
        t = ctx.trend(tr)[b.columns]
        w = b * t
        if off == "renorm":
            s = w.sum(axis=1)
            full = w.div(s.replace(0, np.nan), axis=0).fillna(0.0)
            # fully invested while at least a third of the base is trending
            w = full.mul((3 * s).clip(upper=1.0), axis=0)
        w = finish(ctx, w, vt, sm)
        x, turn = ctx.sim(w)
        rows.append({**dict(zip(NAMES, (uni, wt, lb, tr, off, vt, sm))),
                     **lib.score(x, ctx.rf), "to": turn.loc[lib.SEL_START:].sum() / 14})
        rets.append(x.loc[lib.SEL_START:].to_numpy(np.float32))
    return rows, np.array(rets)


def save(res, name):
    tag = "_stress" if os.environ.get("ATLAS_STEP3_STRESS") == "1" else ""
    df = pd.DataFrame([x for a, _ in res for x in a])
    np.save(f"/home/user/research/{name}{tag}_rets.npy", np.concatenate([b for _, b in res]))
    df.to_pickle(f"/home/user/research/{name}{tag}.pkl")
    print(name + tag, len(df), flush=True)


CTX = None
if __name__ == "__main__":
    CTX = B.Ctx()
    for k in ("sma200", "vsma", "12m", "blend", "blend_slow", "chan"):
        CTX.trend(k)
    keys = list(dict.fromkeys(g[:3] for g in GRID))
    with ProcessPoolExecutor(4) as ex:
        save(list(ex.map(run_chunk, keys)), "f2")
