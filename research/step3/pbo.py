"""Probability of backtest overfitting (Bailey et al., CSCV) per family."""
import sys
from itertools import combinations
import numpy as np, pandas as pd
import lib

def pbo(R, rf, S=12):
    X = R - rf[None, :]
    keep = X.std(axis=1) > 1e-9
    X = X[keep]
    b = np.array_split(np.arange(X.shape[1]), S)
    s1 = np.stack([X[:, i].sum(axis=1) for i in b], 1)
    s2 = np.stack([(X[:, i] ** 2).sum(axis=1) for i in b], 1)
    n = np.array([len(i) for i in b], float)
    combos = np.array([[k in c for k in range(S)] for c in combinations(range(S), S // 2)], float)
    def sr(C):
        m = s1 @ C.T / (n @ C.T); v = s2 @ C.T / (n @ C.T) - m ** 2
        return m / np.sqrt(v)
    i, o = sr(combos), sr(1 - combos)
    best = i.argmax(axis=0); j = np.arange(len(combos))
    chosen = o[best, j]
    rel = (o <= chosen).mean(axis=0)
    return {"n": int(keep.sum()), "pbo": float((rel <= .5).mean()),
            "is_best": float(i[best, j].mean() * np.sqrt(252)),
            "oos_of_best": float(chosen.mean() * np.sqrt(252)),
            "oos_median": float(np.median(o, axis=0).mean() * np.sqrt(252))}

if __name__ == "__main__":
    r, rf, _ = lib.load()
    f = rf.loc[lib.SEL_START:].to_numpy(np.float32)
    spy = lib.sharpe(r.loc[lib.SEL_START:, "SPY"], rf); print("SPY", round(spy, 3))
    for name in sys.argv[1:]:
        R = np.load(f"/home/user/research/{name}_rets.npy")
        g = f
        if name == "f5":
            k = (r.index[r.index >= lib.SEL_START] >= "2010-02-01"); R = R[:, k]; g = f[k]
        print(name, {k: round(v, 3) for k, v in pbo(R, g).items()}, flush=True)
