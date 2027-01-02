"""Round 1: twenty strategies go from training to the loop test."""
import numpy as np
import pandas as pd

import candidates as c
import engine as en
import looptest as lt
from datasets import DS  # noqa: F401

D = c.D
PT = [pd.read_pickle(f"{D}P_train_{t}.pkl") for t in (True, False)]
PO = lt.old().P
ev = pd.read_pickle(D + "evolve_plain1.pkl")["res"]
ex = pd.read_pickle(D + "evolve_ext1.pkl")["res"]
z = np.load(D + "search_random2.npz")
G, S = z["g"].astype(np.int64), z["sc"]
spec = {}
f_best = max(ev, key=lambda f: ev[f]["sc"].max())
spec["best single, all"] = ("plain", ev[f_best]["g"][[ev[f_best]["sc"].argmax()]])
for f in ev:
    i = int(np.argmax(ev[f]["near"] + .25 * ev[f]["sc"]))
    spec[f"stable single, {f}"] = ("plain", ev[f]["g"][[i]])
for f in ev:
    spec[f"committee guided, {f}"] = ("plain", c.diverse(ev[f]["g"], ev[f]["near"]))
spec["committee random top 40"] = ("plain", c.diverse(G, S, 40, 5))
ml = np.array([x.startswith("ml_") for x in en.ALL["s1"]])[G[:, 1]]
spec["committee forecasts (ML)"] = ("plain", c.diverse(G[ml], S[ml], 40, 12))
k = np.concatenate([ex[f]["g"] for f in ex])
q = np.concatenate([ex[f]["near"] for f in ex])
lev, sh = k[:, en.GENES.index("lev")] > 0, k[:, en.GENES.index("short")] > 0
spec["committee borrowing"] = ("extended", c.diverse(k[lev], q[lev]))
spec["committee short"] = ("extended", c.diverse(k[sh], q[sh]))
pd.to_pickle(spec, D + "round1_spec.pkl")
rows = []
for n, (kind, g) in spec.items():
    tr = c.train_stats([c.committee(P, g) for P in PT], PT)
    rows.append(dict(name=n, n=len(g), **tr))
    lt.loop_test(n, c.committee(PO, g), kind, "1974-01-01" if "ML" in n else lt.START, f"round 1, {len(g)} settings")
for n in ("adaptive", "defensive", "growth_trend", "managed_vol", "mix_of_4"):
    tr = c.train_stats([c.classic(P, n) for P in PT], PT)
    rows.append(dict(name="published " + n, n=1, **tr))
    lt.loop_test("published " + n, c.classic(PO, n), "plain", lt.START, "round 1")
t = pd.DataFrame(rows).set_index("name")
t.to_pickle(D + "round1_train.pkl")
pd.set_option("display.width", 250)
print(t.round(2).to_string())
print(lt.show(lt.table()))
