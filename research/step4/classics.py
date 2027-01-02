"""Published multi-asset strategies, with their published settings (no
tuning at all), on any panel. Every function returns weekly weights."""
from __future__ import annotations

import numpy as np
import pandas as pd
from numba import njit

import engine as en
import signals as s


class Ctx:
    def __init__(self, P):
        self.P, self.c, self.d = P, P.roles, P.dates
        self.p = P.extra["prices"].loc[P.dates]
        self.full = P.extra["prices"]
        self.ok = pd.DataFrame(P.avail, P.dates, P.roles)
        self.vol = pd.DataFrame(P.vol, P.dates, P.roles)
        self.cash = (1 + pd.Series(P.rf, P.dates).shift(1).fillna(0)).cumprod()
        self.G = pd.DataFrame(P.G.T, P.dates, s.REG)
        m = pd.Series(P.dates, P.dates).groupby([P.dates.year, P.dates.month]).transform("max")
        self.month = P.dates == pd.DatetimeIndex(m)     # last decision of the month (approx.)

    def sig(self, k):
        return pd.DataFrame(self.P.S[s.SIG.index(k)], self.d, self.c)

    def zero(self):
        return pd.DataFrame(0.0, self.d, self.c)

    def have(self, names):
        return [x for x in names.split() if x in self.c]

    def monthly(self, W):
        W = W.copy()
        keep = self.month.copy()
        keep[0] = True
        W.loc[~keep] = np.nan
        return W.ffill()

    def cashfill(self, W):
        W = W.fillna(0.0)
        W["CASH"] += 1 - W.sum(axis=1)
        return W

    def ret(self, k):                                  # k months
        return self.full.pct_change(21 * k, fill_method=None).loc[self.d]


def gtaa(x, names="EQ INTL LTB REIT CMDTY GOLD", n=200):
    """Faber 2007: equal slices, each held only above its 10-month average."""
    c = x.have(names)
    up = (x.full[c] > x.full[c].rolling(n).mean()).loc[x.d] & x.ok[c]
    W = x.zero()
    W[c] = up.astype(float).div(x.ok[c].sum(axis=1).clip(lower=1), axis=0)
    return x.monthly(x.cashfill(W))


def dual_momentum(x):
    """Antonacci 2012: the better of US and foreign stocks over 12 months
    if it beats cash, otherwise bonds."""
    m = x.ret(12)
    cash = x.cash.pct_change(52).fillna(0)
    W = x.zero()
    a = m["EQ"]
    b = m["INTL"].where(x.ok["INTL"]).fillna(-9)
    W.loc[(a >= b) & (a > cash), "EQ"] = 1.0
    W.loc[(b > a) & (a > cash), "INTL"] = 1.0
    W.loc[a <= cash, "MTB"] = 1.0
    return x.monthly(W)


def adaptive(x, names="EQ INTL EM REIT LTB MTB CMDTY GOLD", k=.5):
    """Butler, Philbrick, Gordillo 2012: best half by 6-month momentum,
    then minimum variance."""
    idx = [x.c.index(c) for c in x.have(names)]
    m = x.ret(6).to_numpy()
    W = np.zeros((len(x.d), len(x.c)))
    for t in range(len(x.d)):
        o = [i for i in idx if x.P.avail[t, i]]
        if not o:
            continue
        o = sorted(o, key=lambda i: -m[t, i])[: max(1, int(np.ceil(len(o) * k)))]
        W[t, o] = en._mv(x.P.cov[t], np.array(o), len(o), np.zeros(0)) if len(o) > 1 else 1.0
    return x.monthly(x.cashfill(pd.DataFrame(W, x.d, x.c)))


def _13612(x):
    return 12 * x.ret(1) + 4 * x.ret(3) + 2 * x.ret(6) + x.ret(12)


def vigilant(x):
    """Keller 2017 (VAA): one best asset, or the best bond as soon as any
    of the four offensive assets has negative fast momentum."""
    m = _13612(x)
    off, de = x.have("EQ INTL EM MTB"), x.have("CORP MTB STB")
    mo, md = m[off].where(x.ok[off]), m[de].where(x.ok[de])
    bad = (mo < 0).any(axis=1)
    W = x.zero()
    for t in range(len(x.d)):
        q = (md if bad.iloc[t] else mo).iloc[t].dropna()
        W.iloc[t, x.c.index(q.idxmax() if len(q) else "CASH")] = 1.0
    return x.monthly(W)


def defensive(x):
    """Keller 2018 (DAA): canaries decide how much goes to safe bonds; the
    rest to the best six of twelve."""
    m = _13612(x)
    can = x.have("EM CORP")
    off = x.have("EQ TECH SMALL INTL EM REIT CMDTY GOLD LTB HY CORP")
    de = x.have("STB MTB CORP")
    W = np.zeros((len(x.d), len(x.c)))
    M, ok = m.to_numpy(), x.P.avail
    for t in range(len(x.d)):
        c = [x.c.index(i) for i in can if ok[t, x.c.index(i)]] or [x.c.index("EQ")]
        bad = np.mean([M[t, i] < 0 for i in c])
        o = sorted([x.c.index(i) for i in off if ok[t, x.c.index(i)]], key=lambda i: -M[t, i])[:6]
        q = sorted([x.c.index(i) for i in de if ok[t, x.c.index(i)]], key=lambda i: -M[t, i])[:1]
        if o:
            W[t, o] += (1 - bad) / len(o)
        if q:
            W[t, q] += bad
    return x.monthly(x.cashfill(pd.DataFrame(W, x.d, x.c)))


def protective(x):
    """Keller 2016 (PAA): top six above their 12-month average; the more
    assets fall below theirs, the more Treasuries."""
    c = x.have("EQ TECH SMALL INTL EM REIT CMDTY GOLD LTB HY CORP")
    mom = (x.full[c] / x.full[c].rolling(252).mean() - 1).loc[x.d].where(x.ok[c])
    n = mom.notna().sum(axis=1)
    good = (mom > 0).sum(axis=1)
    bond = ((n - good) / (n * .5).clip(lower=1)).clip(0, 1)
    rk = mom.rank(axis=1, ascending=False)
    sel = ((rk <= 6) & (mom > 0)).astype(float)
    W = x.zero()
    W[c] = sel.div(sel.sum(axis=1).clip(lower=1), axis=0).mul(1 - bond, axis=0)
    W["MTB"] += 1 - W.sum(axis=1)
    return x.monthly(W)


def parity_trend(x, names="EQ INTL EM REIT LTB MTB CORP CMDTY GOLD", trend=True):
    """Risk parity by asset group, each asset held only in an uptrend."""
    c = x.have(names)
    up = (x.sig("sma200")[c] > 0) if trend else pd.DataFrame(True, x.d, c)
    iv = (1 / x.vol[c]).where(x.ok[c], 0.0)
    g = {k: [i for i in c if (i in s.STOCKS) == (k == 0) and ((i in ("GOLD", "CMDTY")) == (k == 2))] for k in range(3)}
    W = x.zero()
    tot = iv.sum(axis=1)
    for k in g:
        if g[k]:
            W[g[k]] = iv[g[k]].div(iv[g[k]].sum(axis=1).clip(lower=1e-9), axis=0).mul(tot, axis=0)
    W = W.div(W.sum(axis=1).clip(lower=1e-9), axis=0)
    W[c] = W[c].where(up, 0.0)
    return x.monthly(x.cashfill(W))


def growth_trend(x):
    """Philosophical Economics 2016: leave stocks only when unemployment
    is rising AND the trend is down; the rest in the fixed mix."""
    W = x.zero()
    g = x.G["gtt"]
    W["EQ"] = g
    W["CASH"] = 1 - g
    return W


def managed_vol(x):
    """Moreira and Muir 2017, without borrowing: stocks scaled by variance."""
    v = x.full["EQ"].pct_change(fill_method=None).rolling(21).var().loc[x.d]
    w = (v.rolling(260, min_periods=52).median() / v).clip(0, 1).fillna(1.0)
    W = x.zero()
    W["EQ"], W["CASH"] = w, 1 - w
    return W


def mixed(x):
    """Equal mix of four of them."""
    return (gtaa(x) + adaptive(x) + protective(x) + parity_trend(x)) / 4


PLAIN = dict(gtaa=gtaa, dual_momentum=dual_momentum, adaptive=adaptive, vigilant=vigilant, defensive=defensive,
             protective=protective, parity_trend=parity_trend, growth_trend=growth_trend, managed_vol=managed_vol, mix_of_4=mixed)
