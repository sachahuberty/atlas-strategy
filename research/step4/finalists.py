"""The strategies that go to the last test, frozen before it is opened."""
from __future__ import annotations

import pandas as pd

import candidates as c
import round2
import round3
import round4
import round5

D = c.D


def all_strategies():
    """Every strategy of rounds 2 to 4, by name."""
    S = {}
    S.update(round2.strategies(pd.read_pickle(D + "round2_members.pkl")))
    S.update(round3.strategies(pd.read_pickle(D + "round3_members.pkl")))
    S.update(round4.strategies(pd.read_pickle(D + "round4_members.pkl")))
    S.update(round5.strategies(pd.read_pickle(D + "round5_members.pkl")))
    for n in ("defensive", "mix_of_4"):
        S["published " + n] = ("plain", lambda P, n=n: c.classic(P, n))
    for n, (kind, g) in pd.read_pickle(D + "round1_spec.pkl").items():
        S[n] = (kind, lambda P, g=g: c.committee(P, g))
    return S


# Frozen 2027-01-02, before the last test. Ten of the forty survivors: the
# best sums of training and loop-test Sharpe in each class, leaving out
# near copies (weekly correlation above 0.98), plus the simplest one and
# the one where nothing was chosen on results.
FINAL = [
    "committee forecasts (ML)",
    "grand average (6 sleeves, ML)",
    "six sleeves (ML), mean-variance",
    "online stock rotation + published + ML",
    "nothing chosen: crowd + ML + published + online",
    "published mix_of_4",
    "committee short",
    "online stock rotation, 10% risk",
    "grand average (ML), 10% risk",
    "nothing chosen: same, 12% risk",
]
