"""Family 6: sleeves that average many settings, and their blends."""
import itertools
import os

import numpy as np
import pandas as pd

import blocks as B
import f2_risk as F2
import lib

TAG = "_stress" if os.environ.get("ATLAS_STEP3_STRESS") == "1" else ""


def regime(sig):
    """Trend x calm, the signal that held up in both 2001-2007 and 2008-2021."""
    t = (sig["sma200band"] + sig["vsma"]) / 2
    calm = (sig["anomaly"] + sig["lowvol"]) / 2
    return t * calm


def full(ctx, w):
    return w.reindex(columns=ctx.cols).fillna(0.0)


def s_equity(ctx, sig, eq=("SPY", "QQQ"), hedge=0.0, s=None):
    """Equities when the regime is good, best defensive assets otherwise."""
    s = regime(sig) if s is None else s
    w = pd.DataFrame(0.0, ctx.dates, ctx.cols)
    for e in eq:
        w[e] = s * (1 - hedge) / len(eq)
    D = B.defensive_best(ctx, 3)
    return w + D.mul(1 - (1 - hedge) * s, axis=0)


def s_risk(ctx, unis=("core5", "eqgold", "multi9"), wts=("iv", "erc"), lbs=(63, 126), trend="t2", renorm=True):
    """Risk-weighted assets in an uptrend."""
    out = []
    for u, wt, lb in itertools.product(unis, wts, lbs):
        b = F2.base(ctx, u, wt, lb)
        w = b * ctx.trend(trend)[b.columns]
        if renorm:
            t = w.sum(axis=1)
            w = w.div(t.replace(0, np.nan), axis=0).fillna(0.0).mul((3 * t).clip(upper=1), axis=0)
        out.append(full(ctx, B.fill_cash(w)))
    return sum(out) / len(out)


def s_mom(ctx, unis=("core5", "baa11", "div13"), scores=("3m", "6m", "13612U", "sma273"), ks=(3, 4), canary=True):
    """Momentum rotation with the DAA canary and a defensive sleeve."""
    can = (ctx.mom("13612W")[["VWO", "AGG"]] > 0).mean(axis=1) if canary else 1.0
    D = B.defensive_best(ctx, 3)
    out = []
    for u, sc, k in itertools.product(unis, scores, ks):
        s = ctx.mom(sc)[B.UNIVERSES[u]]
        sel = s.rank(axis=1, ascending=False, method="first") <= k
        w = full(ctx, F2.base(ctx, u, "iv", 63, sel)).mul(can, axis=0) if canary else full(ctx, F2.base(ctx, u, "iv", 63, sel))
        out.append(w + D.mul(1 - w.sum(axis=1), axis=0))
    w = sum(out) / len(out)
    return w.rolling(4, min_periods=1).mean()


def s_ml(ctx, pred, unis=("core5", "div13", "multi9"), ks=(3, 4), targets=("scaled", "rank")):
    """Top assets by the average model forecast."""
    D = B.defensive_best(ctx, 3)
    can = (ctx.mom("13612W")[["VWO", "AGG"]] > 0).mean(axis=1)
    out = []
    for t, u, k in itertools.product(targets, unis, ks):
        s = pred[f"avg|{t}"].reindex(index=ctx.dates, columns=B.UNIVERSES[u])
        sel = s.rank(axis=1, ascending=False, method="first") <= k
        w = full(ctx, F2.base(ctx, u, "iv", 63, sel)).mul(can, axis=0)
        out.append(w + D.mul(1 - w.sum(axis=1), axis=0))
    w = sum(out) / len(out)
    return w.rolling(4, min_periods=1).mean()


def ml_score(ctx, preds):
    """Average rank forecast over the learning models and horizons."""
    out = []
    for p in preds:
        m = p["avg|rank"]
        out.append(m / m.loc[:"2021-12-31"].stack().std())
    return (sum(out) / len(out)).reindex(index=ctx.dates, columns=ctx.cols)


def s_opt(ctx, ml=None, unis=("core5", "multi9", "div13"), strengths=(.25, .5), lams=(4., 8.), caps=(.35, .5), prior=.5):
    """Atlas's recipe: equilibrium prior + momentum and ML views, then a
    long-only mean-variance optimiser."""
    from f9_bl import solve
    vol = ctx.r.rolling(252).std().loc[ctx.dates] * np.sqrt(252)
    z = sum((ctx.mom(f"{k}m") - (ctx.cashnav / ctx.cashnav.shift(k * 21) - 1).loc[ctx.dates].to_numpy()[:, None])
            / (vol * np.sqrt(k / 12)) for k in (3, 6, 12)) / 3
    z = z.clip(-2, 2)
    if ml is not None:
        z = (z + ml.clip(-2, 2) + .3) / 2
    out = []
    for u in unis:
        n = B.UNIVERSES[u]
        cov = ctx.cov(n, 126)
        eq = np.array([x in B.EQUITY for x in n], float)
        w0 = .6 * eq / eq.sum() + .4 * (1 - eq) / (1 - eq).sum()
        Z = z[n].fillna(-1).to_numpy()
        for st, lam, cap in itertools.product(strengths, lams, caps):
            W = np.zeros((len(ctx.dates), len(n)))
            for i, S in enumerate(cov):
                S = S * 252
                W[i] = solve(st * Z[i] * np.sqrt(np.diag(S)) + prior * 2.5 * S @ w0, S, lam, cap)
            out.append(full(ctx, B.fill_cash(pd.DataFrame(W, ctx.dates, n))))
    return (sum(out) / len(out)).rolling(4, min_periods=1).mean()


def table(ctx, W, extra=None, **kw):
    rows = {}
    for k, w in W.items():
        x, to = ctx.sim(w, **kw)
        rows[k] = {**lib.score(x, ctx.rf), "to": to.loc[lib.SEL_START:lib.IS_END].sum() / 14}
    return pd.DataFrame(rows).T


if __name__ == "__main__":
    c = B.Ctx()
    sig = pd.read_pickle(f"/home/user/research/sig{TAG}.pkl")
    W = {"SPY": s_equity(c, sig, ("SPY",), s=pd.Series(1.0, c.dates))}
    W["eq SPY"] = s_equity(c, sig, ("SPY",))
    W["eq SPYQQQ"] = s_equity(c, sig)
    W["eq QQQ"] = s_equity(c, sig, ("QQQ",))
    W["eq SPYQQQIWM"] = s_equity(c, sig, ("SPY", "QQQ", "IWM"))
    for u in ("core5", "eqgold", "multi9", "div13"):
        W[f"risk {u}"] = s_risk(c, (u,))
    W["risk avg3"] = s_risk(c)
    W["risk avg3 cash"] = s_risk(c, renorm=False)
    for u in ("core5", "baa11", "div13", "multi9"):
        W[f"mom {u}"] = s_mom(c, (u,))
    W["mom avg3"] = s_mom(c)
    W["mom avg3 nocanary"] = s_mom(c, canary=False)
    E, R, Mo = W["eq SPYQQQ"], W["risk avg3"], W["mom avg3"]
    W["E+R"] = (E + R) / 2
    W["E+M"] = (E + Mo) / 2
    W["R+M"] = (R + Mo) / 2
    W["E+R+M"] = (E + R + Mo) / 3
    print(table(c, W).round(3).to_string())
