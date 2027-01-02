"""Daily returns of every strategy that passed, in training and in the
loop test, to compare them with each other and with a random crowd."""
import numpy as np
import pandas as pd

import finalists as f
import looptest as lt
import signals as s
from datasets import DS, load  # noqa: F401

D = f.D
if __name__ == "__main__":
    t = lt.table()
    S = f.all_strategies()
    ds = load()
    P = pd.read_pickle(D + "P_train_True.pkl")
    M, N = lt.old(), lt.Market(P, ds, "2008-01-01", "2021-12-31")
    a, b = {"S&P 500": M.idx, "fixed mix": M.mix}, {"S&P 500": N.idx, "fixed mix": N.mix}
    for n in t[t.passes].name:
        a[n], b[n] = M.run(S[n][1](M.P)), N.run(S[n][1](P))
    pd.to_pickle(dict(old=pd.DataFrame(a), new=pd.DataFrame(b)), D + "curves.pkl")
    print(len(a))
