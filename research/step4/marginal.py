"""What each building block brings on average, and among the best."""
import sys

import numpy as np
import pandas as pd

import engine as en

z = np.load(f"/home/user/s4/search_{sys.argv[1]}.npz")
g, a, b, sc = z["g"].astype(int), z["a"], z["b"], z["sc"]
print(len(g), "score quantiles", np.quantile(sc, [.01, .1, .5, .9, .99, .999, 1]).round(2))
top = sc >= np.quantile(sc, .99)
for j, k in enumerate(en.GENES):
    t = pd.DataFrame({"v": [str(en.ALL[k][i]) for i in g[:, j]], "sc": sc, "top": top, "mdd": a[:, 1], "b1": a[:, 4], "b2": a[:, 8], "b3": a[:, 12], "b4": a[:, 16]})
    q = t.groupby("v").agg(mean=("sc", "mean"), p90=("sc", lambda x: x.quantile(.9)), share_top=("top", "mean"), mdd=("mdd", "mean"), b1=("b1", "mean"), b2=("b2", "mean"), b3=("b3", "mean"), b4=("b4", "mean"))
    print("\n" + k); print(q.sort_values("p90", ascending=False).round(3).to_string(header=j == 0))
