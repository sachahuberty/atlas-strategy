"""How should a committee be chosen? Answered inside the training years:
choose on three blocks, judge on the fourth, rotate (nested validation)."""
import numpy as np
import pandas as pd

import engine as en
from search import D, engines

Es = engines()
bl = Es[0].bl[1:]
rf = Es[0].P.rf
sh = lambda x: x.mean(-1) / (x.std(-1) + 1e-9) * 52 ** .5


def held_out(g, a, b, label, keep=None, sizes=(1, 10, 40, 150, 500, 1500)):
    if keep is not None:
        g, a, b = g[keep], a[keep], b[keep]
    col = np.array([4, 8, 12, 16])
    out = {}
    for crit in ("mean-std", "mean", "min"):
        for h in range(4):
            k = [i for i in range(4) if i != h]
            f = {"mean-std": lambda q: q.mean(1) - .5 * q.std(1), "mean": lambda q: q.mean(1), "min": lambda q: q.min(1)}[crit]
            s = np.minimum(f(a[:, col[k]]), f(b[:, col[k]]))
            o = np.argsort(-s)[: max(sizes)]
            R = [E.returns(g[o]) - rf for E in Es]
            i, j = bl[h]
            for n in sizes:
                if n <= len(o):
                    out.setdefault((crit, n), []).append(np.mean([sh(r[:n, i:j].mean(0)) for r in R]))
                    if n == 40 or n == 1:
                        out.setdefault((crit, f"{n}, chosen on"), []).append(np.sort(s)[::-1][:n].mean())
    t = pd.DataFrame(out, index=["08-10", "11-14", "15-18", "19-21"]).T
    t["mean"] = t.mean(axis=1)
    print("\n" + label, len(g)); print(t.round(2).to_string())


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    for E in Es[:1]:
        for k, v in E.benchmarks().items():
            print(k, v[[4, 8, 12, 16]].round(2), v[[4, 8, 12, 16]].mean().round(2))
    z = np.load(D + "search_random2.npz")
    g = z["g"].astype(np.int64)
    held_out(g, z["a"], z["b"], "plain")
    s1 = np.array([x.startswith("ml_") for x in en.ALL["s1"]])
    held_out(g, z["a"], z["b"], "plain, main signal = forecasts", s1[g[:, 1]])
    z = np.load(D + "search_ext1.npz")
    g = z["g"].astype(np.int64)
    held_out(g, z["a"], z["b"], "with short positions", g[:, en.GENES.index("short")] > 0)
