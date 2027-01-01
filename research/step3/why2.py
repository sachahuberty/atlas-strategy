import pandas as pd, lib, blocks as B
c = B.Ctx(allow_test=True); R = c.r.fillna(0)
at = pd.read_pickle("/tmp/bt/new2_full.pkl")[0]["atlas"]; pm = pd.read_pickle("/tmp/bt/newbench_full.pkl")[0]["permanent"]
for a, z in (("2014-01-01","2021-12-31"),("2022-01-01","2026-10-22")):
    t = {}
    for n, r in (("Atlas", at), ("Permanent", pm)):
        w = r.weights.shift(1).loc[a:z]; x = w * R.loc[a:z].reindex(columns=w.columns)
        t[n+" weight"] = w.mean(); t[n+" pts/yr"] = x.sum()/(len(x)/252)*100
    t = pd.DataFrame(t); t["asset ret %/yr"] = ((1+R.loc[a:z]).prod()**(252/len(R.loc[a:z]))-1)*100
    print(a, z); print(t.sort_values("Atlas pts/yr").round(2).iloc[[0,1,2,-7,-6,-5,-4,-3,-2,-1]].to_string())
    print("corr of daily returns Atlas/Permanent", round(at.daily_returns.loc[a:z].corr(pm.daily_returns.loc[a:z]),3))
