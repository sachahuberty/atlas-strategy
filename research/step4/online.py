"""Online learning on strategies nobody selected: how long a memory, how
strong a preference for recent winners? Training years only. Because the
pool is random, these results carry no hindsight."""
import itertools

import numpy as np
import pandas as pd

import engine as en
from search import D, engines

FAM = {"all": None, "stock rotation": ("stocks", "sectors", "sect_only"), "core+tech": ("core", "core_nocmd", "gem", "two", "growth"),
       "wide": ("all", "broad", "stable", "no_real")}


def online_returns(R, look, eta, kind):
    """R: T x M excess returns. Weighted average with exponential weights."""
    p = pd.DataFrame(R).shift(1)
    m = p.rolling(look, min_periods=min(look, 52)).mean()
    if kind == "sharpe":
        x = m / (p.rolling(look, min_periods=min(look, 52)).std() + 1e-6) * 52 ** .5
    elif kind == "ewm":
        x = p.ewm(halflife=look / 2, min_periods=26).mean() / (p.ewm(halflife=look / 2, min_periods=26).std() + 1e-6) * 52 ** .5
    else:
        x = m * 52 * 10
    x = x.to_numpy()
    a = np.where(np.isnan(x), 0, x)
    a = np.exp(eta * (a - a.max(1, keepdims=True)))
    a /= a.sum(1, keepdims=True)
    return (a * R).sum(1)


if __name__ == "__main__":
    Es = engines()
    g = en.sample(4000, np.random.default_rng(2024))
    Rs = [(E.returns(g) - E.P.rf).T for E in Es]
    bl = Es[0].bl
    f = lambda x: x.mean() / x.std() * 52 ** .5
    pd.set_option("display.width", 200)
    for fam, us in FAM.items():
        k = np.ones(len(g), bool) if us is None else np.isin(g[:, 0], [en.UNAMES.index(u) for u in us])
        rows = []
        for kind, look, eta in itertools.product(("sharpe", "ewm", "return"), (26, 52, 104, 156, 260), (0, 1, 2, 4, 8, 20)):
            if eta == 0 and (kind, look) != ("sharpe", 26):
                continue
            o = []
            for R in Rs:
                x = online_returns(R[:, k], look, eta, kind)
                o += [f(x[i:j]) for i, j in bl]
            rows.append((kind, look, eta, o[0], o[5], np.mean([o[1:5], o[6:]]), *np.round(o[1:5], 2)))
        t = pd.DataFrame(rows, columns="kind look eta sr sr0 blocks b1 b2 b3 b4".split())
        print("\n", fam, k.sum()); print(t[t.eta == 0].round(2).to_string(index=False, header=False))
        print(t[t.eta > 0].pivot_table(index=["kind", "look"], columns="eta", values="blocks").round(2).to_string())
