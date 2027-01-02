"""Nested validation over 48 years: choose on seven blocks, judge on the
eighth. Does selection add anything to the plain average of everything?"""
import sys

import numpy as np
import pandas as pd

import engine as en
from datasets import DS  # noqa: F401
from search import D, engines

Es = engines()
from both import OLD
Eo = en.Engine(pd.read_pickle(D + "P_old.pkl"), [("1973-01-01", "2006-12-29")] + OLD)
sh = lambda x: x.mean(-1) / (x.std(-1) + 1e-9) * 52 ** .5


def table(names):
    g, B = [], []
    for n in names:
        z, o = np.load(f"{D}search_{n}.npz"), np.load(f"{D}old_{n}.npz")["r"]
        new = np.minimum(z["a"][:, [4, 8, 12, 16]], z["b"][:, [4, 8, 12, 16]])
        g.append(z["g"].astype(np.int64))
        B.append(np.hstack([o[:, [4, 8, 12, 16]], new]))
    return np.vstack(g), np.vstack(B)


def rel(B, ref):
    """Blocks differ in level: judge each strategy against the average one."""
    return B - ref


if __name__ == "__main__":
    g, B = table(sys.argv[1].split(","))
    ref = B.mean(0)
    bo, bn = Eo.benchmarks(), Es[0].benchmarks()
    pd.set_option("display.width", 220)
    nm = ["73-81", "82-89", "90-97", "98-06", "08-10", "11-14", "15-18", "19-21"]
    rows = {k: np.r_[bo[k][[4, 8, 12, 16]], bn[k][[4, 8, 12, 16]]] for k in bo}
    rng = np.random.default_rng(0)

    def judged(order_by_block, labels):
        v = {n: [] for n in labels}
        for h in range(8):
            E, j = (Eo, h) if h < 4 else (Es[0], h - 4)
            a, b = E.bl[1:][j]
            R = (E.returns(g[order_by_block(h)[: max(labels)]]) - E.P.rf)[:, a:b]
            for n in labels:
                v[n].append(sh(R[:n].mean(0)))
        for n, lab in labels.items():
            rows[lab] = np.array(v[n])
    judged(lambda h: rng.permutation(len(g)), {600: "random 600 (no choice)"})
    Z = B - ref
    for lab, f in (("worst block", lambda q: q.min(1)), ("mean - 0.5 std", lambda q: q.mean(1) - .5 * q.std(1)), ("mean", lambda q: q.mean(1))):
        judged(lambda h: np.argsort(-f(Z[:, [i for i in range(8) if i != h]])), {n: f"best {n} by {lab}" for n in (1, 30, 300, 1000)})
    t = pd.DataFrame(rows, nm).T
    t["mean"] = t.mean(axis=1)
    print(len(g)); print(t.round(2).to_string())
    # which blocks' winners keep winning
    c = np.corrcoef(B.T)
    print("correlation of strategy ranks between blocks: within old %.2f, within new %.2f, old-new %.2f" % (
        c[:4, :4][np.triu_indices(4, 1)].mean(), c[4:, 4:][np.triu_indices(4, 1)].mean(), c[:4, 4:].mean()))
