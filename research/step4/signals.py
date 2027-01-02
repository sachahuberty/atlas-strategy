"""Everything a strategy may look at on each weekly decision date.

All signals use closes up to the decision date. Positive = bullish.
Sources: [C] Chan's book, [IE] course, [N] new.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from numba import njit

M = 21
STOCKS = "EQ TECH SMALL INTL EM REIT SFIN SENE SHLT SDIS SSTA SMAT SUTL".split()
DEFENSIVE = "TIPS CMDTY MTB LTB CORP GOLD STB".split()
# Bond returns in excess of cash that end-2021 yields could offer (step 3).
BOND_2021 = dict(LTB=.019, MTB=.015, CORP=.023, HY=.025, TIPS=.015, STB=.005)
SIG = ("mom1 mom3 mom6 mom12 mom12_1 momavg sma50 sma200 vclock cross brk126 "
       "brk252 clenow accel resid rev1w boll dip lowvol noskew nearhigh season "
       "lowcorr carry ml_ridge ml_et ml_lgbm ml_mlp ml_avg").split()
REG = ("none trend200 vclock mom12 trendavg calm lowvol canary breadth "
       "gtt claims credit curve turb hmm autoenc absorb trend_calm "
       "trend_ae gtt_calm infl ml_eq").split()
BLOCKS = [("2008-01-01", "2010-12-31"), ("2011-01-01", "2014-12-31"),
          ("2015-01-01", "2018-12-31"), ("2019-01-01", "2021-12-31")]


@dataclass
class Panel:
    roles: list
    dates: pd.DatetimeIndex          # decision dates
    fwd: np.ndarray                  # T x N return until the next decision
    rf: np.ndarray                   # T, cash return over the same week
    avail: np.ndarray                # T x N, one year of history
    S: np.ndarray                    # K x T x N signals
    vol: np.ndarray                  # T x N annual volatility, 63 days
    cov: np.ndarray                  # T x N x N annual covariance, 126 days
    G: np.ndarray                    # M x T regimes in [0, 1]
    F: np.ndarray                    # 3 x T x N where freed money goes
    extra: dict = field(default_factory=dict)


def weekly_dates(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    iso = idx.isocalendar()
    last = pd.Series(idx, idx).groupby([iso.year, iso.week]).max()
    return pd.DatetimeIndex(sorted(last))


@njit(cache=True)
def _vclock(x, q, n):
    """Course session 7: moving average on a clock that runs with variance."""
    T = len(x)
    cv = np.zeros(T + 1)
    cp = np.zeros(T + 1)
    for t in range(T):
        cv[t + 1] = cv[t] + x[t] * x[t]
        cp[t + 1] = cp[t] + q[t]
    out = np.full(T, np.nan)
    for t in range(252, T):
        budget = n * (cv[t + 1] - cv[max(0, t - 2520)]) / (t + 1 - max(0, t - 2520))
        j = np.searchsorted(cv, cv[t + 1] - budget)
        j = min(max(j, 0, t + 1 - 400), t + 1 - 20)
        out[t] = (cp[t + 1] - cp[j]) / (t + 1 - j)
    return out


@njit(cache=True)
def _clenow(lp, n):
    """Slope of log price times R2, annualised [N]."""
    T = len(lp)
    out = np.full(T, np.nan)
    x = np.arange(n) - (n - 1) / 2
    sx = (x * x).sum()
    for t in range(n - 1, T):
        y = lp[t - n + 1:t + 1]
        if np.isnan(y[0]):
            continue
        m = y.mean()
        b = (x * (y - m)).sum() / sx
        v = ((y - m) ** 2).sum()
        out[t] = b * 252 * (b * b * sx / v if v > 0 else 0.0)
    return out


def remove_tailwind(r: pd.DataFrame, rf: pd.Series, a="2008-01-01", b="2021-12-31"):
    """Training years without hindsight: bonds earn what end-2021 yields
    offered, and no stock group beats the S&P 500 on average (technology
    did by 6 points a year, which nobody knew in 2008)."""
    r = r.copy()
    for k, mu in BOND_2021.items():
        if k in r:
            past = (r[k] - rf).loc[a:b].mean() * 252
            r[k] = r[k] - max(past - mu, 0.0) / 252
    eq = r["EQ"].loc[a:b].mean()
    for k in STOCKS[1:]:
        if k in r:
            r[k] = r[k] - (r[k].loc[a:b].mean() - eq)
    return r


def asset_signals(r: pd.DataFrame, rf: pd.Series, macro: pd.DataFrame) -> dict:
    p = (1 + r.fillna(0.0)).cumprod().where(r.notna().cummax())
    cash = (1 + rf).cumprod()
    lp = np.log(p)
    vol = r.rolling(252, min_periods=120).std()
    v63 = r.rolling(63, min_periods=40).std()
    ex = lambda k: (p / p.shift(k)).sub(cash / cash.shift(k), axis=0)
    z = lambda k: ex(k) / (vol * np.sqrt(k))
    S = {"mom1": z(M), "mom3": z(3 * M), "mom6": z(6 * M), "mom12": z(12 * M)}
    S["mom12_1"] = (p.shift(M) / p.shift(12 * M)).sub(
        cash.shift(M) / cash.shift(12 * M), axis=0) / (vol * np.sqrt(11 * M))
    S["momavg"] = (S["mom1"] + S["mom3"] + S["mom6"] + S["mom12"]) / 4
    S["sma50"] = (p / p.rolling(50).mean() - 1) / (vol * 5)
    S["sma200"] = (p / p.rolling(200).mean() - 1) / (vol * 10)
    vc = pd.DataFrame({c: _vclock(r[c].fillna(0).to_numpy(), p[c].ffill().fillna(1.0).to_numpy(), 200) for c in r}, r.index)
    S["vclock"] = (p / vc.where(p.shift(252).notna()) - 1) / (vol * 10)
    S["cross"] = (p.rolling(50).mean() / p.rolling(200).mean() - 1) / (vol * 9)
    for n in (126, 252):
        lo, hi = p.rolling(n).min(), p.rolling(n).max()
        S[f"brk{n}"] = 3 * ((p - lo) / (hi - lo).replace(0, np.nan) - 0.5)
    S["clenow"] = pd.DataFrame({c: _clenow(lp[c].to_numpy(), 90) for c in r}, r.index) / (vol * 252 ** .5)
    S["accel"] = S["mom3"] - S["mom12"] / 2
    mk = r["EQ"]
    beta = r.rolling(252).cov(mk).div(mk.rolling(252).var(), axis=0)
    e = r - beta.mul(mk, axis=0)
    S["resid"] = e.rolling(252).sum() / (e.rolling(252).std() * 252 ** .5)
    S["resid"]["EQ"] = 0.0
    S["rev1w"] = -(p / p.shift(5) - 1) / (v63 * 5 ** .5)
    S["boll"] = -(p - p.rolling(20).mean()) / p.rolling(20).std()
    S["dip"] = ((p < p.shift(30)) & (p > p.shift(40))).astype(float) * 2 - .5
    lv = np.log(v63)
    S["lowvol"] = -lv.sub(lv.median(axis=1), axis=0)
    S["noskew"] = -r.rolling(126).skew()
    S["nearhigh"] = 1.5 + (p / p.rolling(252).max() - 1) / (vol * 10)
    # same calendar month in past years (Keloharju et al.)
    m = p.resample("ME").last().pct_change(fill_method=None)
    sea = m.groupby(m.index.month).transform(
        lambda x: x.shift(1).rolling(10, min_periods=3).mean())
    sea.index = sea.index - pd.offsets.MonthEnd(1) - pd.Timedelta(days=4)
    S["season"] = (sea / (m.rolling(60, min_periods=24).std().shift(1).to_numpy() + 1e-9)).reindex(
        r.index, method="ffill") * 2
    S["lowcorr"] = -2 * r.rolling(126).corr(mk)
    S["lowcorr"]["EQ"] = -2.0
    car = pd.DataFrame(0.0, r.index, r.columns)
    for c, d in (("LTB", 1.0), ("MTB", .8), ("CORP", .9), ("STB", .3)):
        if c in car:
            car[c] = macro["curve"].to_numpy() * d
    S["carry"] = car
    for c in S:                                  # cash is the yardstick
        S[c] = S[c].clip(-3, 3)
        if "CASH" in S[c]:
            S[c]["CASH"] = 0.0
    return S, p, vol, v63


def _hmm(x: np.ndarray, dates, first=756, step=126):
    """Probability of the calm state: two-state Gaussian HMM refitted every
    six months on the past, filtered (not smoothed) [IE, session 8]."""
    from hmmlearn.hmm import GaussianHMM
    out = np.full(len(x), np.nan)
    for s in range(first, len(x), step):
        past = x[max(0, s - 2520):s]
        h = GaussianHMM(2, "diag", n_iter=50, random_state=0, tol=1e-3)
        try:
            h.fit(past)
        except Exception:
            continue
        calm = int(np.argmin(h.covars_[:, 0].reshape(2, -1)[:, 0]))
        seg = x[max(0, s - 60):s + step]
        ll = h._compute_log_likelihood(seg)
        a = np.log(h.startprob_ + 1e-12) + ll[0]
        res = []
        for t in range(len(seg)):
            if t:
                a = ll[t] + np.log(np.exp(a - a.max()) @ h.transmat_ + 1e-300)
            q = np.exp(a - a.max())
            res.append(q[calm] / q.sum())
        k = len(seg) - len(x[s:s + step])
        out[s:s + step] = res[k:]
    return out


def _autoenc(X: pd.DataFrame, first=756, step=252):
    """Share of calm in the reconstruction error of a small neural
    autoencoder, refitted yearly on the past [IE, session 8]."""
    from sklearn.neural_network import MLPRegressor
    x = X.to_numpy()
    err = np.full(len(x), np.nan)
    cut = np.full(len(x), np.nan)
    for s in range(first, len(x), step):
        past = x[max(0, s - 2520):s]
        mu, sd = past.mean(0), past.std(0) + 1e-9
        P = ((past - mu) / sd).clip(-6, 6)
        n = MLPRegressor(hidden_layer_sizes=(8, 2, 8), activation="tanh", alpha=1e-3, max_iter=60, random_state=0,
                         early_stopping=True).fit(P, P)
        e0 = ((n.predict(P) - P) ** 2).mean(1)
        Q = ((x[s:s + step] - mu) / sd).clip(-6, 6)
        err[s:s + step] = ((n.predict(Q) - Q) ** 2).mean(1)
        cut[s:s + step] = np.quantile(e0, .9)
    e = pd.Series(err, X.index).rolling(10, min_periods=5).mean()
    return (1.5 - e / pd.Series(cut, X.index)).clip(0, 1)


def regimes(r, rf, macro, S, p) -> pd.DataFrame:
    """Market-wide risk appetite between 0 (out) and 1 (in)."""
    eq, q = r["EQ"], p["EQ"]
    v21, v252 = eq.rolling(21).std(), eq.rolling(252).std()
    x = q / q.rolling(200).mean() - 1
    band = pd.Series(np.where(x > .02, 1.0, np.where(x < -.02, 0.0, np.nan)), x.index).ffill().fillna(1.0)
    G = pd.DataFrame({"none": 1.0}, r.index)
    G["trend200"] = band
    G["vclock"] = (S["vclock"]["EQ"] > 0).astype(float)
    G["mom12"] = (S["mom12"]["EQ"] > 0).astype(float)
    G["trendavg"] = (G.trend200 + G.vclock + G.mom12) / 3
    G["calm"] = (2.2 - 1.2 * v21 / v252).clip(0, 1)
    rk = v21.rolling(1260, min_periods=500).rank(pct=True)
    G["lowvol"] = ((.95 - rk) / .3).clip(0, 1)
    far = "EM" if "EM" in r else "SMALL" if "SMALL" in r else "EQ"
    w = lambda c: S["momavg"][c]
    can = (w(far).fillna(w("SMALL") if "SMALL" in r else w("EQ")).fillna(w("EQ")) > 0).astype(float)
    G["canary"] = (can + (w("MTB") > 0)) / 2
    risky = [c for c in r if c not in ("CASH", "STB")]
    G["breadth"] = (S["mom6"][risky] > 0).sum(axis=1) / S["mom6"][risky].notna().sum(axis=1)
    jobs = (macro.unrate_gap <= 0).astype(float)
    G["gtt"] = np.maximum(jobs, band)                # out only if both fail [N]
    G["claims"] = np.maximum((macro.claims_gap <= 0.02).astype(float), band)
    G["credit"] = np.maximum((macro.baa_aaa_gap <= 0.05).astype(float), band)
    inv = (macro.curve.rolling(252, min_periods=60).min() > 0).astype(float)
    G["curve"] = np.maximum(inv, band)
    core = [c for c in ("EQ", "TECH", "LTB", "MTB", "GOLD") if c in r]
    X = r[core].fillna(0.0)
    tu = np.full(len(X), np.nan)
    Xn = X.to_numpy()
    for s in range(504, len(X), 21):                 # turbulence [N]
        past = Xn[max(0, s - 1260):s]
        iv = np.linalg.inv(np.cov(past.T) + 1e-8 * np.eye(len(core)))
        d = Xn[s:s + 21] - past.mean(0)
        tu[s:s + 21] = np.einsum("ij,jk,ik->i", d, iv, d) / len(core)
    t10 = pd.Series(tu, X.index).rolling(10).mean()
    G["turb"] = ((3.0 - t10) / 1.5).clip(0, 1)
    hx = np.column_stack([eq.fillna(0) * 100, np.log(v21.bfill() * 1600)])[:, ::-1].copy()
    G["hmm"] = pd.Series(_hmm(hx, r.index), r.index)
    F = pd.concat({"r": X * 100, "v": np.log(X.rolling(10).std() + 1e-5),
                   "m": X.rolling(21).sum() * 100}, axis=1).fillna(0.0)
    G["autoenc"] = _autoenc(F)
    ab = np.full(len(X), np.nan)
    for s in range(504, len(X), 5):                  # absorption ratio [N]
        c = np.corrcoef(Xn[s - 126:s].T)
        ab[s:s + 5] = np.linalg.eigvalsh(c)[-1] / len(core)
    ab = pd.Series(ab, X.index)
    G["absorb"] = (1 - ((ab - ab.rolling(252).mean()) / ab.rolling(252).std() - .5)).clip(0, 1)
    G["trend_calm"] = G.trendavg * (G.calm + G.lowvol) / 2
    G["trend_ae"] = (G.trend200 + G.vclock) / 2 * (G.autoenc + G.lowvol) / 2
    G["gtt_calm"] = G.gtt * (.5 + .5 * G.calm)
    G["infl"] = (macro.infl_chg < .01).astype(float)
    return G[REG[:-1]].fillna(1.0).clip(0, 1)


def fallbacks(S, r) -> np.ndarray:
    """Where freed money goes: cash; the three strongest defensive assets
    above cash; Treasuries and gold, each only in an uptrend."""
    c = list(r.columns)
    out = []
    w = pd.DataFrame(0.0, r.index, c)
    w["CASH"] = 1.0
    out.append(w)
    names = [x for x in DEFENSIVE if x in c]
    s = S["sma200"][names].where(S["sma200"][names] > 0)
    rk = s.rank(axis=1, ascending=False, method="first")
    w = ((rk <= 3) / 3.0).reindex(columns=c).fillna(0.0)
    w["CASH"] = 1 - w.drop(columns="CASH").sum(axis=1)
    out.append(w)
    w = pd.DataFrame(0.0, r.index, c)
    w["MTB"] = (S["momavg"]["MTB"] > 0) * .6
    w["GOLD"] = (S["momavg"]["GOLD"] > 0) * .4
    w["CASH"] = 1 - w.drop(columns="CASH").sum(axis=1)
    out.append(w)
    return out


def make_panel(ds, tailwind=True, ml: dict | None = None, start=None) -> Panel:
    r, rf = ds.r, ds.rf
    if not tailwind:
        r = remove_tailwind(r, rf)
    S, p, vol, v63 = asset_signals(r, rf, ds.macro)
    G = regimes(r, rf, ds.macro, S, p)
    F = fallbacks(S, r)
    d = weekly_dates(r.index)
    if start is not None:
        d = d[d >= pd.Timestamp(start)]
    for k in ("ridge", "et", "lgbm", "mlp", "avg"):
        x = (ml or {}).get(k)
        S[f"ml_{k}"] = (pd.DataFrame(0.0, d, r.columns) if x is None
                        else x.reindex(index=d, columns=r.columns))
    pos = r.index.get_indexer(d)
    nav = (1 + r.fillna(0.0)).cumprod().to_numpy()
    cash = (1 + rf).cumprod().to_numpy()
    fwd = np.zeros((len(d), r.shape[1]))
    frf = np.zeros(len(d))
    fwd[:-1] = nav[pos[1:]] / nav[pos[:-1]] - 1
    frf[:-1] = cash[pos[1:]] / cash[pos[:-1]] - 1
    avail = (r.notna().cumsum() >= 252).loc[d].to_numpy()
    avail[:, r.columns.get_loc("CASH")] = False     # cash is never "picked"
    R = r.fillna(0.0).to_numpy()
    cov = np.zeros((len(d), r.shape[1], r.shape[1]))
    for i, t in enumerate(pos):
        x = R[max(0, t - 125):t + 1]
        if len(x) > 30:
            c = np.cov(x.T) * 252
            cov[i] = .9 * c + .1 * np.diag(np.diag(c)) + 1e-8 * np.eye(len(c))
    return Panel(
        roles=list(r.columns), dates=d, fwd=fwd, rf=frf, avail=avail,
        S=np.stack([S[k].reindex(d).fillna(0.0).to_numpy() for k in SIG]),
        vol=(v63 * 252 ** .5).loc[d].fillna(1.0).clip(lower=.002).to_numpy(), cov=cov,
        G=G.loc[d].to_numpy().T.copy(),
        F=np.stack([f.loc[d].to_numpy() for f in F]),
        extra={"prices": p, "vol": vol, "G": G, "signals": S},
    )
