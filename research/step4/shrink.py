"""How to weigh a crowd of random strategies. Compares the plain average
with (1) a mean-variance mix shrunk very hard towards it, after Kozak,
Nagel and Santosh 2020, and (2) greedy ensemble building, after Caruana
2004. Judged by leaving one of eight periods out."""
import numpy as np
import pandas as pd

import engine as en
from nested8 import Eo, Es, sh

NM = ["73-81", "82-89", "90-97", "98-06", "08-10", "11-14", "15-18", "19-21"]


def blocks(g):
    """Excess weekly returns of each strategy in each of the 8 periods."""
    a = (Eo.returns(g) - Eo.P.rf).T
    b = (Es[0].returns(g) - Es[0].P.rf).T
    return [a[i:j] for i, j in Eo.bl[1:]] + [b[i:j] for i, j in Es[0].bl[1:]]


def mv(R, lam, steps=300):
    """Long-only weights: maximise mean - variance, pulled to equal."""
    M = R.shape[1]
    mu = R.mean(0)
    X = R - mu
    s2 = R.mean(1).var()
    sr = mu.mean() / s2                      # risk appetite at which equal weights are about right
    w = np.full(M, 1 / M)
    for _ in range(steps):
        gr = mu - s2 * sr * (X.T @ (X @ w)) / len(X) / s2
        gr = gr - gr @ w
        w = w * np.exp(np.clip(gr / (np.abs(mu).mean() * lam) * .1, -.5, .5) - .1 * (np.log(w * M + 1e-12)) * .5)
        w /= w.sum()
    return w


def greedy(Bk, rng, steps=60, bags=12, frac=.3):
    """Adds, with replacement, the member that most improves the average
    block Sharpe, on random halves of the crowd."""
    M = Bk[0].shape[1]
    tot = np.zeros(M)
    for _ in range(bags):
        k = rng.permutation(M)[: int(M * frac)]
        S = [b[:, k] for b in Bk]
        cur = [b.mean(1) * 0 for b in S]
        for n in range(1, steps + 1):
            sc = np.zeros(len(k))
            for c, b in zip(cur, S):
                x = c[:, None] + b
                sc += x.mean(0) / x.std(0)
            i = int(sc.argmax())
            tot[k[i]] += 1
            cur = [c + b[:, i] for c, b in zip(cur, S)]
    return tot / tot.sum()


if __name__ == "__main__":
    rng = np.random.default_rng(8)
    g = en.sample(1200, np.random.default_rng(555))
    B = blocks(g)
    # standardise each period so that none dominates
    sd = [b.mean(1).std() for b in B]
    rows = {"plain average": [], **{f"shrunk mean-variance, {l}": [] for l in (30, 10, 3, 1)}, "greedy ensemble": []}
    for h in range(8):
        tr = [B[i] / sd[i] for i in range(8) if i != h]
        X = np.vstack(tr)
        rows["plain average"].append(sh(B[h].mean(1)))
        for l in (30, 10, 3, 1):
            rows[f"shrunk mean-variance, {l}"].append(sh(B[h] @ mv(X, l)))
        rows["greedy ensemble"].append(sh(B[h] @ greedy(tr, rng)))
    t = pd.DataFrame(rows, NM).T
    t["mean"] = t.mean(axis=1)
    print(t.round(2).to_string())
