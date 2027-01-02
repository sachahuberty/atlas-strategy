"""Evaluates random strategies on the older years as well, in four blocks,
so that a choice can be judged over 48 years. both.py <search name>"""
import sys
import time

import numpy as np
import pandas as pd

import engine as en
from datasets import DS  # noqa: F401
from search import D

OLD = [("1973-01-01", "1981-12-31"), ("1982-01-01", "1989-12-31"), ("1990-01-01", "1997-12-31"), ("1998-01-01", "2006-12-29")]
if __name__ == "__main__":
    n = sys.argv[1]
    z = np.load(f"{D}search_{n}.npz")
    E = en.Engine(pd.read_pickle(D + "P_old.pkl"), [("1973-01-01", "2006-12-29")] + OLD)
    g = z["g"].astype(np.int64)
    t = time.time()
    R = np.vstack([E.evaluate(g[i:i + 10000]) for i in range(0, len(g), 10000)])
    np.savez_compressed(f"{D}old_{n}.npz", r=R.astype(np.float32))
    print(len(g), round(time.time() - t), {k: v.round(2).tolist() for k, v in E.benchmarks().items()})
