"""Family 1: momentum rotation grid (selection data only)."""
import itertools
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import lib

CASH = "BIL"
UNIVERSES = {
    "all": None,
    "div13": "SPY QQQ IWM EFA VWO VNQ DBC GLD TLT IEF LQD HYG TIP".split(),
    "haa8": "SPY IWM VEA VWO DBC VNQ IEF TLT".split(),
    "baa11": "SPY QQQ IWM EFA VWO VNQ DBC GLD TLT HYG LQD".split(),
    "core5": "SPY QQQ GLD TLT IEF".split(),
}
DEFENSIVE = "TIP DBC BIL IEF TLT LQD AGG".split()
M = 21


def signals(r, dates):
    """Every signal at every decision date, from data up to that date."""
    p = (1 + r.fillna(0.0)).cumprod()
    p = p.where(r.notna().cummax())
    mom = {k: p / p.shift(k * M) - 1 for k in (1, 3, 6, 12)}
    s = {
        "13612U": sum(mom.values()) / 4,
        "13612W": (12 * mom[1] + 4 * mom[3] + 2 * mom[6] + mom[12]) / 4,
        "12-1": p.shift(M) / p.shift(12 * M) - 1,
        "6m": mom[6],
        "3m": mom[3],
        "12m": mom[12],
        "sma13": p / p.rolling(13 * M).mean() - 1,
        "sma200": p / p.rolling(200).mean() - 1,
    }
    vol63 = r.rolling(63).std()
    s["13612U/vol"] = s["13612U"] / (r.rolling(252, min_periods=200).std() * np.sqrt(252))
    return {k: v.loc[dates] for k, v in s.items()}, vol63.loc[dates]


def canary(sig, kind):
    u, w, sma = sig["13612U"], sig["13612W"], sig["sma200"]
    if kind == "none":
        return pd.Series(1.0, u.index)
    if kind == "TIP":
        return (u["TIP"] > 0).astype(float)
    if kind == "SPY200":
        return (sma["SPY"] > 0).astype(float)
    if kind == "BAA4":
        ok = (w[["SPY", "VWO", "VEA", "AGG"]] > 0) | w[["SPY", "VWO", "VEA", "AGG"]].isna()
        return ok.all(axis=1).astype(float)
    if kind == "DAA":
        return (w[["VWO", "AGG"]] > 0).mean(axis=1)
    raise ValueError(kind)


def defensive(sig, kind, cols):
    idx = sig["13612U"].index
    out = pd.DataFrame(0.0, idx, cols)
    if kind == "cash":
        out[CASH] = 1.0
        return out
    s = sig["sma13"][DEFENSIVE]
    top = s.rank(axis=1, ascending=False, method="first") <= 3
    bil = s[CASH].fillna(0.0)
    for c in DEFENSIVE:
        good = top[c] & (s[c] > bil) & (c != CASH)
        out[c] += good / 3.0
    out[CASH] += 1.0 - out.sum(axis=1)
    return out


def targets(sig, vol, cfg, cols):
    uni, score, k, wt, absf, can, dfn, smooth = cfg
    names = [c for c in cols if c != CASH] if UNIVERSES[uni] is None else UNIVERSES[uni]
    s = sig[score][names]
    sel = s.rank(axis=1, ascending=False, method="first") <= k
    if wt == "eq":
        base = sel / float(k)
    else:
        iv = (1.0 / vol[names]).where(sel, 0.0)
        base = iv.div(iv.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
    if absf == "pos":
        base = base.where(s > 0, 0.0)
    elif absf == "cash":
        base = base.where(s.gt(sig[score][CASH].fillna(0.0), axis=0), 0.0)
    c = canary(sig, can)
    base = base.mul(c, axis=0).fillna(0.0)
    w = base.reindex(columns=cols).fillna(0.0)
    w = w.add(defensive(sig, dfn, cols).mul(1.0 - w.sum(axis=1), axis=0))
    if smooth > 1:
        w = w.rolling(smooth, min_periods=1).mean()
    return w


GRID = list(itertools.product(
    UNIVERSES,
    ["13612U", "13612W", "12-1", "6m", "3m", "12m", "13612U/vol", "sma13"],
    [2, 3, 4, 6],
    ["eq", "iv"],
    ["none", "pos", "cash"],
    ["none", "TIP", "SPY200", "BAA4", "DAA"],
    ["cash", "best3"],
    [1, 4],
))
NAMES = ["uni", "score_kind", "k", "wt", "absf", "canary", "defn", "smooth"]


def _run(chunk):
    r, rf, _ = lib.load()
    dates = lib.decision_dates(r)
    sig, vol = signals(r, dates)
    cols = list(r.columns)
    rows, rets = [], []
    for cfg in chunk:
        x, turn = lib.simulate(targets(sig, vol, cfg, cols), r)
        rows.append({**dict(zip(NAMES, cfg)), **lib.score(x, rf),
                     "to": turn.loc[lib.SEL_START:].sum() / 14})
        rets.append(x.loc[lib.SEL_START:].to_numpy(np.float32))
    return rows, np.array(rets)


if __name__ == "__main__":
    grid = GRID[:int(sys.argv[1])] if len(sys.argv) > 1 else GRID
    chunks = [grid[i::64] for i in range(64)]
    with ProcessPoolExecutor(4) as ex:
        res = list(ex.map(_run, [c for c in chunks if c]))
    df = pd.DataFrame([x for a, _ in res for x in a])
    tag = "_stress" if os.environ.get("ATLAS_STEP3_STRESS") == "1" else ""
    np.save(f"/home/user/research/f1{tag}_rets.npy",
            np.concatenate([b for _, b in res]))
    df.to_pickle(f"/home/user/research/f1{tag}.pkl")
    print(len(df))
