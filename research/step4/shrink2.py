"""Settings of the two ensemble methods, still one period left out. Pool:
plain strategies, or with short positions and borrowing."""
import sys

import numpy as np
import pandas as pd

import engine as en
from nested8 import sh
from shrink import NM, blocks, greedy, mv

ext = sys.argv[1] == "ext"
g = en.sample(1000, np.random.default_rng(556 + ext), ext)
B = blocks(g)
sd = [b.mean(1).std() for b in B]
rows = {}
S = {"plain average": None, **{f"mv {l}": ("mv", l) for l in (1, .3, .1, .03)},
     **{f"greedy steps {s} share {f}": ("g", s, f) for s, f in ((15, .1), (15, .3), (60, .1), (60, .3), (60, 1.0))}}
for n, k in S.items():
    v = []
    for h in range(8):
        tr = [B[i] / sd[i] for i in range(8) if i != h]
        if k is None:
            v.append(sh(B[h].mean(1)))
        elif k[0] == "mv":
            v.append(sh(B[h] @ mv(np.vstack(tr), k[1])))
        else:
            v.append(sh(B[h] @ greedy(tr, np.random.default_rng(1), k[1], 1 if k[2] == 1.0 else 20, k[2])))
    rows[n] = v
t = pd.DataFrame(rows, NM).T
t["mean"] = t.mean(axis=1)
print(sys.argv[1]); print(t.round(2).to_string())
