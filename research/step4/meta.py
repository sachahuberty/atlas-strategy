"""Machine learning on the strategies themselves: each week, forecast the
next four weeks of 400 random strategies from their own record, what they
hold and the market regimes, then average the best tenth. Refitted yearly
on the past only. meta.py train|old"""
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import engine as en
import signals as s

warnings.filterwarnings("ignore")
D = "/home/user/s4/"
H = 4
POOL = 400


def pool():
    g = en.sample(POOL + 20, np.random.default_rng(77))
    return g[np.random.default_rng(78).permutation(len(g))[:POOL]]


def features(P, g):
    E = en.Engine(P, [(str(P.dates[0].date()), str(P.dates[-1].date()))])
    R = (E.returns(g) - P.rf).T                            # R[t]: week t -> t+1
    past = pd.DataFrame(R).shift(1).fillna(0.0)
    F = {}
    for k in (4, 13, 26, 52, 104, 260):
        m, v = past.rolling(k, min_periods=4).mean(), past.rolling(k, min_periods=4).std()
        F[f"sh{k}"] = (m / (v + 1e-4) * k ** .5).clip(-4, 4)
    F["vol13"] = np.log(past.rolling(13, min_periods=4).std() + 1e-4)
    nav = (1 + past).cumprod()
    F["dd"] = nav / nav.rolling(260, min_periods=1).max() - 1
    st = [i for i, c in enumerate(P.roles) if c in s.STOCKS]
    bd = [i for i, c in enumerate(P.roles) if c in ("LTB", "MTB", "CORP", "TIPS", "STB")]
    re = [i for i, c in enumerate(P.roles) if c in ("GOLD", "CMDTY")]
    ex = np.stack([np.stack([W[:, j].sum(1) for j in (st, bd, re)], 1) for W in (E.weights(q) for q in g)], 1)
    for j, n in enumerate(("stocks", "bonds", "real")):
        F[n] = pd.DataFrame(ex[:, :, j])
    X = np.stack([np.nan_to_num(f.to_numpy()) for f in F.values()], 2)
    X = np.concatenate([X, np.repeat(P.G[1:].T[:, None, :], len(g), 1)], 2).astype(np.float32)
    y = pd.DataFrame(R).rolling(H).sum().shift(-H + 1).to_numpy()
    vol = pd.DataFrame(R).shift(1).expanding(26).std().to_numpy() * H ** .5
    y = np.clip(y / (vol + 1e-3), -3, 3)
    return X, y.astype(np.float32)


def year(a):
    path, yr, kind = a
    z = np.load(path)
    X, y, d = z["X"], z["y"], pd.DatetimeIndex(z["d"])
    t0 = pd.Timestamp(f"{yr}-01-01")
    k = np.where((d <= t0 - pd.Timedelta(weeks=H + 1)) & (d >= t0 - pd.DateOffset(years=15)))[0]
    k = k[52::2]
    te = np.where((d >= t0) & (d < t0 + pd.DateOffset(years=1)))[0]
    A, b = X[k].reshape(-1, X.shape[2]), y[k].ravel()
    ok = np.isfinite(b)
    A, b = A[ok], b[ok]
    mu, sd = A.mean(0), A.std(0) + 1e-6
    if kind == "lgbm":
        from lightgbm import LGBMRegressor
        m = LGBMRegressor(n_estimators=80, num_leaves=4, learning_rate=.03, min_child_samples=2000, subsample=.3, subsample_freq=1,
                          colsample_bytree=.4, reg_lambda=100, n_jobs=1, verbose=-1, random_state=0)
    else:
        from sklearn.linear_model import Ridge
        m = Ridge(alpha=len(b) * .1)
    m.fit((A - mu) / sd, b)
    p = m.predict(((X[te] - mu) / sd).reshape(-1, X.shape[2])).reshape(len(te), -1)
    yt = y[te]
    f = np.isfinite(yt).all(1)
    ic = np.corrcoef(p[f].ravel(), yt[f].ravel())[0, 1] if f.sum() > 10 else np.nan
    xs = np.nanmean([np.corrcoef(p[i], yt[i])[0, 1] for i in np.where(f)[0][::4]]) if f.sum() > 10 else np.nan
    return yr, kind, te, p, ic, xs


if __name__ == "__main__":
    ph = sys.argv[1]
    t = time.time()
    g = pool()
    out = {}
    for f, years in ([("P_old", range(1975, 2007))] if ph == "old" else [("P_train_True", range(2009, 2022)), ("P_train_False", range(2009, 2022))]):
        P = pd.read_pickle(f"{D}{f}.pkl")
        X, y = features(P, g)
        np.savez(f"{D}meta_{f}.npz", X=X, y=y, d=P.dates.to_numpy())
        with ProcessPoolExecutor(4) as ex:
            res = list(ex.map(year, [(f"{D}meta_{f}.npz", yr, k) for k in ("lgbm", "ridge") for yr in years]))
        E = en.Engine(P, [(f"{years[0]}-01-01", str(P.dates[-1].date()))])
        WG = np.stack([E.weights(q) for q in g], 1)          # T x M x N
        base = E.book(WG.mean(1))[1]
        for kind in ("lgbm", "ridge"):
            W = WG.mean(1).copy()
            r = [q for q in res if q[1] == kind]
            for _, _, te, p, _, _ in r:
                th = np.quantile(p, .9, axis=1, keepdims=True)
                a = (p >= th) / (p >= th).sum(1, keepdims=True)
                W[te] = np.einsum("tm,tmn->tn", a, WG[te])
            out[f, kind] = pd.DataFrame(W, P.dates, P.roles)
            b = E.book(W)[1]
            print(f, kind, "correlation of forecasts with the next 4 weeks %.3f, among strategies %.3f | Sharpe %.2f vs plain average %.2f, drop %.2f (%.0fs)" % (
                np.nanmean([q[4] for q in r]), np.nanmean([q[5] for q in r]), b[0], base[0], b[1], time.time() - t), flush=True)
    pd.to_pickle(out, f"{D}meta_{ph}.pkl")
