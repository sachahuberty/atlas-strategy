"""Machine-learning forecasts of each asset's next four weeks.

One panel (all assets, every week), refitted once a year on the past only,
with a five-week gap so that no target overlaps the forecast date.
Usage: ml.py <phase> where phase = train (2006-2021) or old (1972-2006).
"""
from __future__ import annotations

import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import signals as s
from datasets import DS, load  # noqa: F401  (DS is needed to unpickle)

warnings.filterwarnings("ignore")
OUT = "/home/user/s4/"
H = 4                                             # weeks ahead
GROUP = {**{k: 0 for k in s.STOCKS}, "REIT": 0, "LTB": 1, "MTB": 1, "STB": 1,
         "CORP": 1, "HY": 0, "TIPS": 1, "GOLD": 2, "CMDTY": 2}
GRID = {
    "ridge": [dict(a=a) for a in (30, 300, 3000)],
    "et": [dict(d=d, leaf=l) for d, l in ((4, 100), (6, 50), (10, 20))],
    "lgbm": [dict(nl=n, n=t) for n, t in ((4, 100), (8, 150), (31, 400))],
    "mlp": [dict(h=h, a=a) for h, a in (((8,), 10.0), ((32, 16), 10.0), ((64, 32), .1))],
}


def table(ds, tailwind=True) -> pd.DataFrame:
    r = ds.r if tailwind else s.remove_tailwind(ds.r, ds.rf)
    S, p, vol, v63 = s.asset_signals(r, ds.rf, ds.macro)
    G = s.regimes(r, ds.rf, ds.macro, S, p).drop(columns="none")
    d = s.weekly_dates(r.index)
    cash = (1 + ds.rf).cumprod().loc[d]
    pw = p.loc[d]
    fwd = (pw.shift(-H) / pw).sub(cash.shift(-H) / cash, axis=0)
    yy = (fwd / (v63.loc[d] * np.sqrt(5 * H))).clip(-3, 3)
    ok = (r.notna().cumsum() >= 252).loc[d]
    rows = []
    common = pd.concat([G.loc[d].add_prefix("g_"), ds.macro.loc[d].add_prefix("m_"),
                        pd.DataFrame({f"eq_{k}": S[k]["EQ"].loc[d] for k in ("mom1", "mom12", "vclock", "nearhigh")}),
                        pd.DataFrame({f"bd_{k}": S[k]["MTB"].loc[d] for k in ("mom1", "mom12")})], axis=1)
    for c in r.columns:
        if c == "CASH":
            continue
        t = pd.DataFrame({k: S[k][c].loc[d] for k in S})
        t["lv"] = np.log(v63[c].loc[d] * 252 ** .5 + 1e-4)
        for g in range(3):
            t[f"is{g}"] = float(GROUP[c] == g)
        t = pd.concat([t, common], axis=1)
        t["y"], t["role"], t["ok"] = yy[c], c, ok[c]
        rows.append(t)
    t = pd.concat(rows)
    t.index.name = "date"
    t = t.reset_index().set_index(["date", "role"]).sort_index()
    return t[t.pop("ok")].fillna({c: 0.0 for c in t if c != "y"})


def fit(kind, kw, X, y):
    if kind == "ridge":
        from sklearn.linear_model import Ridge
        return [Ridge(alpha=kw["a"]).fit(X, y)]
    if kind == "et":
        from sklearn.ensemble import ExtraTreesRegressor
        return [ExtraTreesRegressor(150, max_depth=kw["d"], min_samples_leaf=kw["leaf"], max_features=.4,
                                    bootstrap=True, max_samples=.5, random_state=0).fit(X, y)]
    if kind == "lgbm":
        from lightgbm import LGBMRegressor
        return [LGBMRegressor(n_estimators=kw["n"], num_leaves=kw["nl"], learning_rate=.03, min_child_samples=200,
                              subsample=.5, subsample_freq=1, colsample_bytree=.4, reg_lambda=50, n_jobs=1,
                              verbose=-1, random_state=0).fit(X, y)]
    from sklearn.neural_network import MLPRegressor
    return [MLPRegressor(hidden_layer_sizes=kw["h"], alpha=kw["a"], learning_rate_init=2e-3, batch_size=256,
                         max_iter=12, random_state=q).fit(X, y) for q in range(3)]


def walk(args):
    """Yearly walk-forward; returns forecasts and the fit on past vs future."""
    kind, j, t, first, last, apply = args
    kw = GRID[kind][j]
    dates = t.index.get_level_values(0)
    f = [c for c in t if c != "y"]
    pred, diag = [], []
    for y in range(first, last + 1):
        t0 = pd.Timestamp(f"{y}-01-01")
        tr = t[(dates <= t0 - pd.Timedelta(weeks=H + 1)) & (dates >= t0 - pd.DateOffset(years=15))].dropna()
        src = t if apply is None else apply
        dd = src.index.get_level_values(0)
        te = src[(dd >= t0) & (dd < t0 + pd.DateOffset(years=1))]
        if len(te) == 0 or len(tr) < 800:
            continue
        mu, sd = tr[f].mean(), tr[f].std() + 1e-9
        Z = lambda q: ((q[f] - mu) / sd).clip(-5, 5).to_numpy()
        ms = fit(kind, kw, Z(tr), tr.y.to_numpy())
        pi = np.mean([m.predict(Z(tr)) for m in ms], axis=0)
        po = np.mean([m.predict(Z(te)) for m in ms], axis=0)
        k = te.y.notna().to_numpy()
        diag.append((y, np.corrcoef(pi, tr.y)[0, 1], np.corrcoef(po[k], te.y[k])[0, 1] if k.sum() > 50 else np.nan))
        pred.append(pd.Series(po / (pi.std() + 1e-9), te.index))
    return kind, j, pd.concat(pred), pd.DataFrame(diag, columns=["year", "ic_in", "ic_out"])


def wide(x):
    return x.unstack("role").clip(-3, 3)


def main(phase):
    t0 = time.time()
    ds = load("us", False)
    if phase == "train":
        # the loop test's years must stay unseen: learn from 2006 on
        cut, first, last = pd.Timestamp("2006-01-01"), 2007, 2021
    else:
        cut, first, last = pd.Timestamp("1971-01-01"), 1974, 2006
    jobs, out = [], {}
    for tw in ((True, False) if phase == "train" else (True,)):
        t = table(ds, tw)
        d = t.index.get_level_values(0)
        t = t[(d >= cut) & (d <= pd.Timestamp(f"{last}-12-31"))]
        d = t.index.get_level_values(0)
        # the last targets may not look past the end of the phase
        t.loc[d > d.unique()[-H - 1], "y"] = np.nan
        for kind in GRID:
            for j in (range(3) if phase == "train" else [CHOSEN[kind]]):
                jobs.append((tw, (kind, j, t, first, last, None)))
    with ProcessPoolExecutor(4) as ex:
        for (tw, _), (kind, j, p, dg) in zip(jobs, ex.map(walk, [a for _, a in jobs])):
            out[tw, kind, j] = (wide(p), dg)
            print(tw, kind, GRID[kind][j], "IC past %.3f  next year %.3f  hit years %.2f" % (
                dg.ic_in.mean(), dg.ic_out.mean(), (dg.ic_out > 0).mean()), round(time.time() - t0), flush=True)
    pd.to_pickle(out, OUT + f"ml_{phase}.pkl")


# best on 2007-2021 (the most regularised of each, except the network)
CHOSEN = {"ridge": 2, "et": 0, "lgbm": 0, "mlp": 1}
if __name__ == "__main__":
    main(sys.argv[1])
