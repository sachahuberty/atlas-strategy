"""Family 5: machine learning on a weekly panel, yearly walk-forward."""
import itertools
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import blocks as B
import f2_risk as F2
import lib
import regimes

FWD = int(os.environ.get("ML_FWD", 20))      # trading days ahead
PLAIN = os.environ.get("ML_PLAIN") == "1"     # drop the market-wide features
FIRST = 2010
MODELS = ["ridge", "rf", "et", "lgbm", "xgb", "mlp"]
TARGETS = ["scaled", "rank"]


def panel(ctx):
    """One row per (date, asset): features at the date, forward target."""
    r, p = ctx.r, ctx.p
    vol1, vol3, vol12 = (r.rolling(n).std() * np.sqrt(252) for n in (21, 63, 252))
    F = {}
    for k in (1, 3, 6, 12):
        F[f"mom{k}"] = (p / p.shift(k * 21) - 1) / (vol12 * np.sqrt(k / 12))
    F["mom12_1"] = (p.shift(21) / p.shift(252) - 1) / vol12
    F["rev1w"] = (p / p.shift(5) - 1) / (vol3 / np.sqrt(52))
    F["sma50"] = (p / p.rolling(50).mean() - 1) / vol3
    F["sma200"] = (p / p.rolling(200).mean() - 1) / vol12
    F["dd1y"] = (p / p.rolling(252).max() - 1) / vol12
    F["vol1"] = vol1
    F["volratio"] = vol1 / vol12
    F["skew"] = r.rolling(126).skew()
    F["corr_spy"] = r.rolling(126).corr(r["SPY"])
    F["corr_ief"] = r.rolling(126).corr(r["IEF"])
    m = regimes.features(ctx)
    mk = {"m_vol": m.vol1, "m_sma200": m.sma200, "m_credit": m.credit, "m_corr": m["corr"],
          "m_bond": p["IEF"] / p["IEF"].shift(126) - 1, "m_term": (p["TLT"] / p["IEF"]).pct_change(63, fill_method=None)}
    d = ctx.dates
    names = [c for c in ctx.cols if c != B.CASH]
    X = pd.concat({k: v.loc[d, names].stack(future_stack=True) for k, v in F.items()}, axis=1)
    for k, v in mk.items():
        X[k] = v.loc[d].reindex(X.index.get_level_values(0)).to_numpy()
    bk = ctx.buckets.reindex(names)
    for b in bk.unique():
        X["b_" + b] = (bk.reindex(X.index.get_level_values(1)) == b).astype(float).to_numpy()
    ex = (p.shift(-FWD) / p - 1).sub(ctx.cashnav.shift(-FWD) / ctx.cashnav - 1, axis=0)
    y = (ex / (vol3 * np.sqrt(FWD / 252))).loc[d, names]
    rank = y.rank(axis=1, pct=True) - 0.5
    Y = pd.DataFrame({"scaled": y.clip(-3, 3).stack(future_stack=True),
                      "rank": rank.stack(future_stack=True)})
    end = pd.Series(r.index, r.index).shift(-FWD).loc[d]   # when the target is known
    X["_end"] = end.reindex(X.index.get_level_values(0)).to_numpy()
    return X, Y


def make(name):
    from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
    from sklearn.linear_model import Ridge
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if name == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=1000.0))
    if name == "rf":
        return RandomForestRegressor(150, max_depth=5, min_samples_leaf=100, max_features=0.4, random_state=0)
    if name == "et":
        return ExtraTreesRegressor(150, max_depth=6, min_samples_leaf=100, max_features=0.5, random_state=0)
    if name == "lgbm":
        from lightgbm import LGBMRegressor
        return LGBMRegressor(n_estimators=150, learning_rate=0.03, num_leaves=8, min_child_samples=200,
                             subsample=0.7, subsample_freq=1, colsample_bytree=0.6, reg_lambda=10,
                             random_state=0, n_jobs=1, verbose=-1)
    if name == "xgb":
        from xgboost import XGBRegressor
        return XGBRegressor(n_estimators=150, learning_rate=0.03, max_depth=3, min_child_weight=200,
                            subsample=0.7, colsample_bytree=0.6, reg_lambda=10, random_state=0, n_jobs=1)
    if name == "mlp":
        # an average of five small networks, as single ones are unstable
        from sklearn.ensemble import VotingRegressor
        return make_pipeline(StandardScaler(), VotingRegressor([
            (f"n{i}", MLPRegressor(hidden_layer_sizes=(16, 8), alpha=1.0, learning_rate_init=2e-3,
                                   max_iter=25, early_stopping=True, random_state=i)) for i in range(5)]))
    raise ValueError(name)


def fit_predict(job):
    model, target, year = job
    X, Y = PANEL
    feat = [c for c in X.columns if c != "_end" and not (PLAIN and c.startswith(("m_", "b_")))]
    dates = X.index.get_level_values(0)
    start = pd.Timestamp(f"{year}-01-01")
    tr = (X["_end"] < start).to_numpy() & X[feat].notna().all(axis=1).to_numpy() & Y[target].notna().to_numpy()
    te = (dates.year == year) & X[feat].notna().all(axis=1).to_numpy()
    m = make(model).fit(X.loc[tr, feat].to_numpy(), Y.loc[tr, target].to_numpy())
    return job, pd.Series(m.predict(X.loc[te, feat].to_numpy()), X.index[te])


def predictions(ctx, last):
    global PANEL
    PANEL = panel(ctx)
    jobs = list(itertools.product(MODELS, TARGETS, range(FIRST, last + 1)))
    jobs.sort(key=lambda j: j[0] in ("rf", "et", "mlp"), reverse=True)
    with ProcessPoolExecutor(4) as ex:
        res = list(ex.map(fit_predict, jobs))
    out = {}
    for m, t in itertools.product(MODELS, TARGETS):
        s = pd.concat([v for (a, b, _), v in res if (a, b) == (m, t)]).unstack()
        out[f"{m}|{t}"] = s.sort_index()
    for t in TARGETS:       # consensus model (session 7)
        z = [out[f"{m}|{t}"].rank(axis=1, pct=True) for m in MODELS]
        out[f"avg|{t}"] = sum(
            out[f"{m}|{t}"] / out[f"{m}|{t}"].loc[:"2021-12-31"].stack().std() for m in MODELS) / len(MODELS)
    return out


PANEL = None
GRID = list(itertools.product(["div13", "multi9", "core5"], [1, 2, 3, 4, 5], ["eq", "iv"],
                              ["none", "pos", "DAA"], ["cash", "best3"], [0, .10, .12]))


def port_chunk(key):
    ctx = CTX
    pr = PRED[key]
    d = ctx.dates[ctx.dates.year >= FIRST]
    iv = 1 / (ctx.r.rolling(63).std().loc[ctx.dates])
    can = (ctx.mom("13612W")[["VWO", "AGG"]] > 0).mean(axis=1)
    rows, rets = [], []
    for uni, k, wt, filt, defn, vt in GRID:
        if k >= len(B.UNIVERSES[uni]):
            continue
        names = B.UNIVERSES[uni]
        s = pr.reindex(index=ctx.dates, columns=names)
        sel = (s.rank(axis=1, ascending=False, method="first") <= k).astype(float)
        w = sel / k
        if wt == "iv":
            w = sel * iv[names]
            w = w.div(w.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
        if filt == "pos":
            w = w.where(s > 0, 0.0)
        elif filt == "DAA":
            w = w.mul(can, axis=0)
        w = w.reindex(columns=ctx.cols).fillna(0.0)
        if defn == "best3":
            w = w.add(DEF.mul(1 - w.sum(axis=1), axis=0))
        w = F2.finish(ctx, w, vt, 4).loc[d]
        x, turn = ctx.sim(w)
        sc = lib.score(x, ctx.rf, pd.Timestamp("2010-02-01"), pd.Timestamp("2016-01-01"))
        rows.append({"model": key, "uni": uni, "k": k, "wt": wt, "filt": filt, "defn": defn, "vt": vt,
                     **sc, "to": turn.loc["2010":].sum() / 12})
        rets.append(x.loc[lib.SEL_START:].to_numpy(np.float32))
    return rows, np.array(rets)


CTX = DEF = PRED = None
if __name__ == "__main__":
    tag = "_stress" if os.environ.get("ATLAS_STEP3_STRESS") == "1" else ""
    CTX = B.Ctx()
    DEF = B.defensive_best(CTX)
    PRED = predictions(CTX, 2021)
    pd.to_pickle(PRED, f"/home/user/research/f5_pred{tag}.pkl")
    X, Y = PANEL
    for k, v in PRED.items():     # weekly rank correlation with what came next
        y = Y["rank"].unstack().reindex_like(v)
        ic = v.rank(axis=1).corrwith(y.rank(axis=1), axis=1)
        print(f"{k:14s} IC {ic.mean():.3f}  t(4w) {ic.mean() / ic.std() * np.sqrt(len(ic) / 4):.2f}", flush=True)
    with ProcessPoolExecutor(4) as ex:
        F2.save(list(ex.map(port_chunk, PRED)), "f5")
