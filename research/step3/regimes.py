"""Regime signals on the stock market, each in [0, 1] (1 = risk on).

Models from the course (session 7 and 8 notebooks: HMM with 4 states on
volatility, 1- and 3-month returns and their spread; K-Means; autoencoder
anomaly score), from session 10 (z-score dips) and from Chan ch. 8
(high yield credit, volatility). Everything is refitted each January on
past data only, and states are labelled by their own past market return."""
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

import blocks as B

warnings.filterwarnings("ignore")


def features(ctx):
    r, p = ctx.r, ctx.p
    s = r["SPY"]
    f = pd.DataFrame(index=r.index)
    f["vol1"] = s.rolling(20).std() * np.sqrt(252)
    f["ret1"] = p["SPY"] / p["SPY"].shift(20) - 1
    f["ret3"] = p["SPY"] / p["SPY"].shift(60) - 1
    f["spread"] = f["ret3"] - f["ret1"]
    f["sma50"] = p["SPY"] / p["SPY"].rolling(50).mean() - 1
    f["sma200"] = p["SPY"] / p["SPY"].rolling(200).mean() - 1
    g = s.clip(lower=0).ewm(alpha=1 / 14).mean()
    l = (-s.clip(upper=0)).ewm(alpha=1 / 14).mean()
    f["rsi"] = 100 - 100 / (1 + g / l)
    dn = s.clip(upper=0) ** 2
    f["dvol"] = np.sqrt(dn.ewm(halflife=21).mean() * 252)
    f["corr"] = s.rolling(63).corr(r["IEF"])
    f["credit"] = (p["LQD"] / p["IEF"]).pct_change(63, fill_method=None)
    return f


def _label_by_market(states, fwd, n):
    """Share of full risk per state: past mean/vol of the market in it."""
    out = np.zeros(n)
    for k in range(n):
        x = fwd[states == k]
        if len(x) > 20 and x.mean() > 0:
            out[k] = 1.0
    return out


def refit_years(ctx):
    return sorted({d.year for d in ctx.dates if d.year >= 2008})


def hmm_signal(ctx, n_states=4, cols=("vol1", "ret1", "ret3", "spread"), seed=42):
    """Filtered (not smoothed) state probabilities x state risk-on label."""
    from hmmlearn.hmm import GaussianHMM
    f = features(ctx)[list(cols)].dropna()
    fd = f.loc[f.index.isin(ctx.dates) | (f.index < ctx.dates[0])]
    wk = f.resample("W-FRI").last().dropna()
    mkt = ctx.r["SPY"].resample("W-FRI").apply(lambda x: (1 + x).prod() - 1).reindex(wk.index)
    nxt = mkt.shift(-1)
    sig = pd.Series(np.nan, ctx.dates)
    for y in refit_years(ctx):
        tr = wk.loc[:f"{y - 1}-12-31"]
        sc = StandardScaler().fit(tr)
        best = None
        for sd in range(seed, seed + 3):
            m = GaussianHMM(n_states, "diag", n_iter=60, random_state=sd, min_covar=1e-2)
            try:
                m.fit(sc.transform(tr))
                ll = m.score(sc.transform(tr))
            except Exception:
                continue
            if best is None or ll > best[0]:
                best = (ll, m)
        m = best[1]
        st = m.predict(sc.transform(tr))
        # contemporaneous + next week market return by state, past only
        after = nxt.loc[tr.index].fillna(0).to_numpy().copy()
        after[-1] = 0.0      # that week ends in the year being predicted
        lab = _label_by_market(st, mkt.loc[tr.index].to_numpy() + after, n_states)
        full = wk.loc[:f"{y}-12-31"]
        Z = sc.transform(full)
        logB = m._compute_log_likelihood(Z)
        a = np.log(m.startprob_ + 1e-12) + logB[0]
        lT = np.log(m.transmat_ + 1e-12)
        pr = np.empty(len(full))
        for t in range(len(full)):
            if t:
                a = np.logaddexp.reduce(a[:, None] + lT, axis=0) + logB[t]
            a = a - np.logaddexp.reduce(a)
            pr[t] = np.exp(a) @ lab
        s = pd.Series(pr, full.index)
        d = ctx.dates[ctx.dates.year == y]
        # weekly stamps are Fridays: take the last one at or before the decision's week end
        s.index = s.index.to_period("W-FRI")
        sig.loc[d] = s.reindex(d.to_period("W-FRI")).to_numpy()
    return sig.fillna(1.0)


def kmeans_signal(ctx, k=4):
    f = features(ctx)[["vol1", "ret1", "ret3", "sma200", "credit", "corr"]].dropna()
    nxt = ctx.p["SPY"].shift(-5) / ctx.p["SPY"] - 1
    sig = pd.Series(np.nan, ctx.dates)
    for y in refit_years(ctx):
        tr = f.loc[:f"{y - 1}-12-24"]
        sc = StandardScaler().fit(tr)
        km = KMeans(k, random_state=42, n_init=5).fit(sc.transform(tr))
        fwd = nxt.reindex(tr.index)
        fwd = fwd.where(fwd.index <= tr.index[-1]).fillna(0).to_numpy()
        lab = _label_by_market(km.labels_, fwd, k)
        d = ctx.dates[ctx.dates.year == y]
        sig.loc[d] = lab[km.predict(sc.transform(f.reindex(d).ffill().bfill()))]
    return sig.fillna(1.0)


def autoencoder_signal(ctx, q=0.95, seeds=(0, 1, 2), hidden=(6, 2, 6)):
    """Reconstruction error above its past q-quantile = anomaly = risk off.
    The signal is the share of the seeds' networks that see nothing odd."""
    return pd.concat([_ae_one(ctx, q, sd, hidden) for sd in seeds], axis=1).mean(axis=1)


def _ae_one(ctx, q, seed, hidden):
    f = features(ctx)[["vol1", "ret1", "sma50", "sma200", "rsi", "dvol", "credit", "corr"]]
    f = f.dropna(axis=1, how="all").dropna()
    sig = pd.Series(np.nan, ctx.dates)
    for y in refit_years(ctx):
        tr = f.loc[:f"{y - 1}-12-31"]
        sc = StandardScaler().fit(tr)
        Z = sc.transform(tr)
        ae = MLPRegressor(hidden_layer_sizes=hidden, activation="tanh", max_iter=150, random_state=seed,
                          early_stopping=False).fit(Z, Z)
        err = ((ae.predict(Z) - Z) ** 2).mean(axis=1)
        d = ctx.dates[ctx.dates.year == y]
        z = sc.transform(f.reindex(d).ffill().bfill())
        e = ((ae.predict(z) - z) ** 2).mean(axis=1)
        sig.loc[d] = (e <= np.quantile(err, q)).astype(float)
    return sig.fillna(1.0)


def ae_ensemble(ctx, pool=None):
    """Average of 18 autoencoders (3 shapes x 3 seeds x 2 thresholds)."""
    global _C
    _C = ctx
    jobs = [(q, sd, h) for h in ((6, 2, 6), (4,), (2,)) for sd in (0, 1, 2) for q in (.9, .95)]
    with ProcessPoolExecutor(4) as ex:
        return sum(ex.map(_ae_job, jobs)) / len(jobs)


def _ae_job(a):
    return _ae_one(_C, *a)


def all_signals(ctx):
    d = ctx.dates
    f = features(ctx)
    out = {"none": pd.Series(1.0, d)}
    for k in ("sma200", "vsma", "12m", "blend", "blend_slow"):
        out[k] = ctx.trend(k)["SPY"]
    # 200-day average with a 2% band: switch only once the band is crossed
    x = f["sma200"]
    st = pd.Series(np.where(x > .02, 1.0, np.where(x < -.02, 0.0, np.nan)), x.index).ffill().fillna(1.0)
    out["sma200band"] = st.loc[d]
    hy = ctx.p["HYG"] / ctx.p["IEF"]
    hy = hy.where(hy.notna(), ctx.p["LQD"] / ctx.p["IEF"])
    cr = (hy / hy.rolling(100, min_periods=40).mean() - 1)
    out["credit"] = (cr > 0).astype(float).loc[d]
    v = f["vol1"]
    out["lowvol"] = (v < v.expanding(252).quantile(0.8)).astype(float).loc[d]
    # z-score dip (session 10): buy the market back when it is stretched
    p = ctx.p["SPY"]
    z = (p - p.rolling(20).mean()) / p.rolling(20).std()
    dip = ((z < -2) & (f["rsi"] < 35)).rolling(5).max()
    out["sma200_dip"] = pd.concat([out["sma200"], dip.loc[d] * .5], axis=1).max(axis=1)
    out["hmm4"] = hmm_signal(ctx)
    out["hmm2"] = hmm_signal(ctx, 2, ("vol1", "ret1"))
    import jump
    out["jump"] = jump.signal(ctx.r["SPY"], ctx.rf, d, 50.0).fillna(1.0)
    out["kmeans"] = kmeans_signal(ctx)
    out["anomaly"] = ae_ensemble(ctx)
    out["lowvol_trend"] = (out["lowvol"] + out["blend"]) / 2
    out["vote3"] = ((out["sma200"] + out["credit"] + out["lowvol"]) >= 2).astype(float)
    out["avg4"] = (out["blend"] + out["vsma"] + out["credit"] + out["hmm4"]) / 4
    out["anom_trend"] = (out["anomaly"] + out["blend"]) / 2
    out["anom_lowvol"] = (out["anomaly"] + out["lowvol"]) / 2
    out["anom_lv_trend"] = (out["anomaly"] + out["lowvol"] + out["blend"]) / 3
    out["avg6"] = (out["blend"] + out["vsma"] + out["credit"] + out["hmm4"]
                   + out["lowvol"] + out["anomaly"]) / 6
    return out
