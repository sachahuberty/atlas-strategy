"""Month-end flows, added on top of any weekly strategy.

Stocks tend to earn their return around the turn of the month (Lakonishok
and Smidt 1988, McConnell and Xu 2008) and Treasuries in its last days,
when index funds lengthen their bonds (Hartley and Schwarz 2019). The
trading calendar is known in advance, so this uses no future price."""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

import daily
import signals as s

BONDS = ("LTB", "MTB", "CORP", "TIPS")


def month_days(idx: pd.DatetimeIndex):
    """Trading day counted from the start (1, 2...) and the end (1 = last)."""
    g = pd.Series(idx, idx).groupby([idx.year, idx.month])
    return (g.cumcount() + 1).to_numpy(), (g.cumcount(ascending=False) + 1).to_numpy()


def overlay(W: pd.DataFrame, idx: pd.DatetimeIndex, before=4, after=3, h=.5, bond_off=0, bond_on=0, k=.5):
    """Daily targets. On the last `before` and first `after` days a share
    `h` of the portfolio outside stocks goes to stocks; in the first
    `bond_off` days bonds go to cash; in the last `bond_on` days a share `k`
    of cash goes to ten-year Treasuries."""
    idx = idx[(idx >= W.index[0]) & (idx <= W.index[-1])]
    first, last = month_days(idx)
    # the row of day t is held during day t+1
    f1, l1 = np.append(first[1:], 1), np.append(last[1:], 20)
    w = W.reindex(idx, method="ffill").to_numpy().copy()
    c = list(W.columns)
    eq, ca, mt = c.index("EQ"), c.index("CASH"), c.index("MTB")
    b = [c.index(x) for x in BONDS if x in c]
    st = [c.index(x) for x in s.STOCKS if x in c]
    off = f1 <= bond_off
    m = w[:, b].sum(1) * off
    w[np.ix_(off, b)] = 0
    w[:, ca] += m
    on = l1 <= bond_on
    m = np.maximum(w[:, ca], 0) * k * on
    w[:, ca] -= m
    w[:, mt] += m
    tom = (f1 <= after) | (l1 <= before)
    rest = [i for i in range(len(c)) if i not in st]
    pos = np.maximum(w[:, rest], 0)
    take = pos * (h * tom)[:, None]
    w[:, rest] -= take
    w[:, eq] += take.sum(1)
    D = pd.DataFrame(w, idx, c)
    key = tom.astype(int) + 2 * off + 4 * on
    dec = np.isin(idx, W.index)
    ch = np.append(True, key[1:] != key[:-1])
    return D[dec | ch]


GRID = [dict(before=a, after=b, h=h, bond_off=o, bond_on=n) for (a, b), h, (o, n) in itertools.product(
    ((3, 3), (4, 3), (4, 2), (5, 3)), (0.0, .25, .5, 1.0), ((0, 0), (3, 0), (5, 0), (0, 4), (0, 8), (3, 4), (5, 8)))]
GRID = [g for g in GRID if not (g["h"] == 0 and (g["before"], g["after"]) != (4, 3))]


if __name__ == "__main__":
    import candidates as c
    from datasets import DS, load  # noqa: F401
    ds = load()
    P = pd.read_pickle(c.D + "P_train_True.pkl")
    G = pd.read_pickle(c.D + "round2_members.pkl")
    base = {"cash": pd.DataFrame(np.eye(len(P.roles))[[P.roles.index("CASH")] * len(P.dates)], P.dates, P.roles),
            "fixed mix": c.fixed_mix(P), "committee 500": c.committee(P, G["all"]), "stocks 300": c.committee(P, G["stocks"]),
            "ML 300": c.committee(P, G["ml"])}
    f = lambda x: x.mean() / (x.std() + 1e-12) * 252 ** .5
    for n, W in base.items():
        R = {}
        for i, g in enumerate(GRID):
            x, tu = daily.backtest(overlay(W["2007-12-01":], ds.r.index, **g), ds.r, ds.rf)
            R[i] = (x - ds.rf)["2008":"2021"]
        R = pd.DataFrame(R)
        B = pd.concat([f(R[a:b]) for a, b in s.BLOCKS], axis=1)
        x0 = [i for i, g in enumerate(GRID) if g["h"] == 0 and g["bond_off"] == g["bond_on"] == 0][0]
        sc = lambda Q: Q.mean(axis=1) - .5 * Q.std(axis=1, ddof=0)
        nest = np.mean([B[h][sc(B[[j for j in range(4) if j != h]]).idxmax()] for h in range(4)])
        o = sc(B).idxmax()
        print(f"{n}: without {f(R[x0]):.2f} {B.loc[x0].round(2).tolist()} | best {f(R[o]):.2f} {B.loc[o].round(2).tolist()} {GRID[o]} | "
              f"median of {len(GRID)} {f(R).median():.2f} | chosen on 3, judged on the 4th {nest:.2f} vs {B.loc[x0].mean():.2f} without", flush=True)
        t = pd.DataFrame(GRID).assign(sr=f(R))
        if n == "committee 500":
            print(t.pivot_table(index=["bond_off", "bond_on"], columns="h", values="sr").round(2).to_string())
            print(t.pivot_table(index=["before", "after"], columns="h", values="sr").round(2).to_string())
