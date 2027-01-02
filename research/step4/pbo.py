"""Probability of backtest overfitting (Bailey et al. 2015) on the training
years: split the weeks in 12 slices, choose on every half, look at the rank
of the choice on the other half. For the best single strategy and for
committees of the best 300."""
import itertools

import numpy as np

import engine as en
from search import engines

E = engines()[0]
g = en.sample(6000, np.random.default_rng(12))
i, j = E.bl[0]
R = (E.returns(g) - E.P.rf)[:, i:j].T
sl = np.array_split(np.arange(len(R)), 12)
m, q = np.array([R[k].sum(0) for k in sl]), np.array([(R[k] ** 2).sum(0) for k in sl])
n = np.array([len(k) for k in sl])


def sr(k):
    k = list(k)
    a = m[k].sum(0) / n[k].sum()
    v = q[k].sum(0) / n[k].sum() - a * a
    return np.where(v > 1e-9, a / np.sqrt(np.maximum(v, 1e-9)) * 52 ** .5, 0.0)


rng = np.random.default_rng(0)
C = [c for c in itertools.combinations(range(12), 6)]
C = [C[k] for k in rng.permutation(len(C))[:200]]
one, deg, com, crowd, ins = [], [], [], [], []
for c in C:
    o = [k for k in range(12) if k not in c]
    a, b = sr(c), sr(o)
    w = a.argmax()
    one.append((b < b[w]).mean())
    deg.append((a[w], b[w]))
    top = np.argsort(-a)[:300]
    w2 = np.concatenate([sl[k] for k in o])
    f = lambda x: x.mean() / x.std() * 52 ** .5
    com.append(f(R[w2][:, top].mean(1)))
    crowd.append(f(R[w2].mean(1)))
deg = np.array(deg)
print("best single: PBO %.0f%% (share of splits where the winner lands in the worse half), Sharpe %.2f when chosen, %.2f after" % (
    100 * (np.array(one) < .5).mean(), *deg.mean(0)))
print("committee of the best 300: Sharpe after %.2f; plain average of all %d strategies: %.2f; committee better in %.0f%% of splits" % (
    np.mean(com), len(g), np.mean(crowd), 100 * (np.array(com) > np.array(crowd)).mean()))
