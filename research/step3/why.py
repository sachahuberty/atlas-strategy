"""Post-hoc explanation of the test result. Diagnostic only: nothing is chosen from it."""
import pandas as pd, numpy as np, lib, blocks as B, finalists as FN
c = B.Ctx(allow_test=True); a, z = "2022-01-01", "2026-10-22"
at = pd.read_pickle("/tmp/bt/new2_full.pkl")[0]["atlas"]
W = pd.read_pickle("/home/user/research/final_test_weights.pkl")
bucket = {"equity": ["SPY","QQQ","IWM","EFA","VWO","EEM","ACWI","VNQ"], "gold": ["GLD"], "commod": ["DBC","SLV","USO"], "cash": ["BIL","SHY"]}
inv = {t: k for k, v in bucket.items() for t in v}
R = c.r.fillna(0)
def table(w):
    w = w.reindex(R.index).ffill().shift(1).loc[a:z].fillna(0); con = w * R.loc[a:z].reindex(columns=w.columns).fillna(0)
    g = lambda x: x.T.groupby(lambda t: inv.get(t, "bonds")).sum().T
    return g(w).mean(), g(con).sum() / (len(con) / 252)
rows = {}
for k, w in {"Current Atlas": at.weights, **{k: W[k] for k in W if k[0] in "125"}}.items():
    m, q = table(w); rows[k + " | avg weight"] = m; rows[k + " | pts/yr"] = q * 100
print(pd.DataFrame(rows).T.round(2).to_string())
D = pd.read_pickle("/home/user/research/compare_daily.pkl").loc[a:z]
print(D.groupby(D.index.year).apply(lambda q: (1 + q).prod() - 1).T.round(3).to_string())
