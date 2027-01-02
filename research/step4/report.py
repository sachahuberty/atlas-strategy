"""Numbers and files for the write-up."""
import json

import numpy as np
import pandas as pd

import finalists as f
import looptest as lt
from datasets import load
from final import passes

D, OUT = f.D, "/home/user/atlas-strategy/reports/step4/"
SURV = ["nothing chosen: crowd + ML + published + online", "published mix_of_4", "committee short"]
cur = pd.read_pickle(D + "final_curves.pkl")
rng = np.random.default_rng(3)
# joint luck check over the three markets never used before, same weeks drawn in each
E = {}
for m in ("europe", "japan", "china"):
    rf = load(m, True).rf
    for n in SURV + ["index", "fixed mix"]:
        x = cur[n, m]
        E[m, n] = (1 + x).resample("W-FRI").prod() - (1 + rf.reindex(x.index)).resample("W-FRI").prod()
E = pd.DataFrame(E)
V = E.to_numpy()
T = len(V)
sr = lambda X: np.nanmean(X, 0) / np.nanstd(X, 0) * 52 ** .5
pos = {k: i for i, k in enumerate(E.columns)}
g = lambda s, n, ref: np.mean([s[pos[m, n]] - s[pos[m, ref]] for m in ("europe", "japan", "china")])
s0 = sr(V)
bs = []
for _ in range(4000):
    st = rng.integers(0, T, T // 26 + 1)
    bs.append(sr(V[np.concatenate([(np.arange(26) + a) % T for a in st])[:T]]))
for n in SURV:
    for ref in ("index", "fixed mix"):
        d = np.array([g(b, n, ref) for b in bs])
        print(f"{n} minus {ref}: average Sharpe gain {g(s0, n, ref):+.2f}, chance under no gain {((d - d.mean()) >= g(s0, n, ref)).mean():.3f}")
t = lt.table()
tr = pd.concat([pd.read_pickle(f"{D}round{k}_train.pkl") for k in range(1, 6)])
tr = tr[~tr.index.duplicated(keep="last")]
t = t.set_index("name").join(tr[["sr", "sr0", "mdd"]].rename(columns={"sr": "train_sharpe", "sr0": "train_sharpe_no_tailwind", "mdd": "train_drop"}))
R = json.load(open(D + "final.json"))
t["last_test"] = [("passes" if passes(R[n])[3] else "fails") if n in R else "" for n in t.index]
c = ["kind", "note", "train_sharpe", "train_sharpe_no_tailwind", "train_drop", "sharpe", "ret", "vol", "mdd", "idx", "idx_ret", "idx_mdd", "mix", "h1", "h2", "hard", "turn", "p",
     "r1", "r2", "r3", "r4", "r5", "passes", "last_test"]
t = t[c].rename(columns={"sharpe": "test_sharpe", "ret": "test_return", "vol": "test_vol", "mdd": "test_drop", "passes": "passes_loop_test"}).sort_values(["last_test", "passes_loop_test", "test_sharpe"], ascending=False)
t.round(4).to_csv(OUT + "strategies_tested.csv")
json.dump(R, open(OUT + "last_test.json", "w"), indent=1)
pd.DataFrame({f"{m}: {n}": (1 + x).cumprod().resample("W-FRI").last() for (n, m), x in cur.items() if n in SURV + ["index", "fixed mix"]}).round(5).to_csv(OUT + "last_test_curves.csv")
print(len(t), t.passes_loop_test.sum(), (t.last_test == "passes").sum())
print(tr[~tr.sent.fillna(True).astype(bool)].round(2).to_string())
