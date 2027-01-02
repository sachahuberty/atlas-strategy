"""The ten finalists against the current Atlas (with its trend filter), on
identical weeks up to 2026-10-22, where its curves from step 3 end."""
import numpy as np
import pandas as pd

import finalists as f
from datasets import load

D = f.D
cur = pd.read_pickle(D + "final_curves.pkl")
START = {"us": "2022", "europe": "2014", "japan": "2014", "china": "2018"}
FILE = {"us": "us_check", "europe": "europe", "japan": "japan", "china": "china"}
rows, rel = {}, {}
for m in START:
    a = pd.read_csv(f"/home/user/atlas-strategy/reports/regional/{FILE[m]}_curves.csv", index_col=0, parse_dates=True)
    a = a.loc[str(int(START[m]) - 1) + "-12-25":]
    rf = load(m, True).rf
    nav = {n: (1 + cur[n, m]).cumprod() for n in f.FINAL + ["index", "fixed mix"]}
    nav["rf"] = (1 + rf.loc[cur["index", m].index]).cumprod()
    N = pd.DataFrame(nav).reindex(a.index, method="ffill")
    N["Atlas today"], N["Atlas without filter"], N["Atlas fixed mix"], N["index check"] = a.atlas, a.atlas_no_filter, a.permanent, a["index"]
    R = N.pct_change(fill_method=None).iloc[1:].dropna()
    E = R.drop(columns="rf").sub(R.rf, axis=0)
    sr = E.mean() / E.std() * 52 ** .5
    W = (1 + R).cumprod()
    dd = (W / W.cummax() - 1).min()
    ret = W.iloc[-1] ** (52 / len(W)) - 1
    for n in sr.index:
        rows.setdefault(n, {})[m] = sr[n]
        rel.setdefault(n, {})[m] = f"{ret[n]:.1%} / {dd[n]:.0%}"
    rows.setdefault("correlation mix_of_4 with Atlas", {})[m] = E["published mix_of_4"].corr(E["Atlas today"])
t = pd.DataFrame(rows).T
t["average"] = t.mean(axis=1)
pd.set_option("display.width", 200)
print(t.round(2).to_string())
print(pd.DataFrame(rel).T.to_string())
