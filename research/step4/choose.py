"""Table used to freeze the finalists: training, loop test, gain over a
random crowd, and how alike the survivors are."""
import numpy as np
import pandas as pd

import looptest as lt

c = pd.read_pickle("/home/user/s4/curves.pkl")
o, n = c["old"], c["new"]
rf = lt.old().rf
t = lt.table().set_index("name")
f = lambda x: (x - rf.reindex(x.index)).mean() / (x - rf.reindex(x.index)).std() * 252 ** .5
k = [x for x in o if x not in ("S&P 500", "fixed mix")]
crowd = "crowd 1000, no training"
T = pd.DataFrame({"class": t.kind.reindex(k), "train": [f(n[x]) for x in k], "test 75-06": [f(o[x]["1975":]) for x in k],
                  "crowd p": [lt.pvalue(o[x]["1975":], o[crowd]["1975":], rf, 4000) for x in k],
                  "ret": t.ret.reindex(k), "mdd": t.mdd.reindex(k), "hard": t.hard.reindex(k), "turn": t.turn.reindex(k)}, k)
T["sum"] = T["train"] + T["test 75-06"]
pd.set_option("display.width", 220)
print("S&P 500 train %.2f test %.2f | fixed mix %.2f %.2f" % (f(n["S&P 500"]), f(o["S&P 500"]["1975":]), f(n["fixed mix"]), f(o["fixed mix"]["1975":])))
print(T.sort_values(["class", "sum"], ascending=False).round(3).to_string())
w = pd.concat([o["1975":], n]).resample("W-FRI").sum()
C = w[k].corr()
C.to_pickle("/home/user/s4/corr.pkl")
print(C.loc[T.sort_values("sum", ascending=False).index[:14], T.sort_values("sum", ascending=False).index[:14]].round(2).to_string(header=False))
