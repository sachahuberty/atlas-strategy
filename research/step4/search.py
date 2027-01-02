"""Mass search on the training years. Writes genomes and results in
chunks: search.py <name> <number> <seed> [extended]."""
import sys
import time
import warnings

import numpy as np
import pandas as pd

import engine as en

warnings.filterwarnings("ignore")
D = "/home/user/s4/"


def engines():
    return [en.Engine(pd.read_pickle(f"{D}P_train_{t}.pkl")) for t in (True, False)]


def score(R):
    """Average of the four blocks' Sharpe minus half their spread."""
    b = R[:, [4, 8, 12, 16]]
    return b.mean(1) - .5 * b.std(1)


def run(Es, g, n0=20000, log=print):
    a, b = [], []
    t = time.time()
    for i in range(0, len(g), n0):
        a.append(Es[0].evaluate(g[i:i + n0]))
        b.append(Es[1].evaluate(g[i:i + n0]))
    a, b = np.vstack(a), np.vstack(b)
    sc = np.minimum(score(a), score(b))
    log(f"{len(g)} strategies in {time.time() - t:.0f}s, best score {sc.max():.2f}")
    return a, b, sc


if __name__ == "__main__":
    name, n, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    Es = engines()
    g = en.sample(n, np.random.default_rng(seed), len(sys.argv) > 4)
    g = g[np.random.default_rng(seed + 1).permutation(len(g))]
    a, b, sc = run(Es, g)
    np.savez_compressed(f"{D}search_{name}.npz", g=g.astype(np.int8), a=a.astype(np.float32), b=b.astype(np.float32), sc=sc)
    for E in Es:
        for k, v in E.benchmarks().items():
            print(k, "Sharpe %.2f" % v[0], "score %.2f" % score(np.append(v, 0)[None])[0], "drop %.2f" % v[1])
