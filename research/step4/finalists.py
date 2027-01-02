"""The strategies that go to the last test, frozen before it is opened."""
from __future__ import annotations

import pandas as pd

import candidates as c
import round2
import round3
import round4

D = c.D


def all_strategies():
    """Every strategy of rounds 2 to 4, by name."""
    S = {}
    S.update(round2.strategies(pd.read_pickle(D + "round2_members.pkl")))
    S.update(round3.strategies(pd.read_pickle(D + "round3_members.pkl")))
    S.update(round4.strategies(pd.read_pickle(D + "round4_members.pkl")))
    for n, (kind, g) in pd.read_pickle(D + "round1_spec.pkl").items():
        S[n] = (kind, lambda P, g=g: c.committee(P, g))
    return S
