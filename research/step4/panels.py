"""Builds the panels (signals, regimes, forecasts) once and stores them."""
import sys
import warnings

import numpy as np
import pandas as pd

import signals as s
from datasets import DS, load  # noqa: F401
from ml import CHOSEN, OUT

warnings.filterwarnings("ignore")


def forecasts(phase, tw):
    o = pd.read_pickle(OUT + f"ml_{phase}.pkl")
    m = {k: o[tw, k, j][0] for k, j in CHOSEN.items()}
    m["avg"] = sum(x.fillna(0) for x in m.values()) / len(m) * 1.3
    return m


def add_ml_regime(P):
    """Appetite from the forecast for stocks (last regime)."""
    x = P.S[s.SIG.index("ml_avg")][:, P.roles.index("EQ")]
    P.G = np.vstack([P.G, np.clip(.5 + x, 0, 1)])
    return P


if __name__ == "__main__":
    ds = load()
    if sys.argv[1] == "train":
        for tw in (True, False):
            P = s.make_panel(ds, tw, forecasts("train", tw), "2007-01-01")
            pd.to_pickle(add_ml_regime(P), OUT + f"P_train_{tw}.pkl")
    else:
        d = DS("old", ds.r[:"2006-12-29"], ds.rf[:"2006-12-29"], ds.macro[:"2006-12-29"])
        P = s.make_panel(d, True, forecasts("old", True), "1972-01-01")
        pd.to_pickle(add_ml_regime(P), OUT + "P_old.pkl")
