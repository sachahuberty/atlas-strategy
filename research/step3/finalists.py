"""The finalists, as functions of a context. Frozen before the test."""
import pandas as pd

import f6_sleeves as F

MODELS = ["ridge", "et", "lgbm", "mlp"]
HORIZONS = [(20, False), (10, False), (10, True), (20, True), (60, False), (60, True)]


def sleeves(ctx, sig, preds):
    ml = F.ml_score(ctx, preds)
    return {
        "E": F.s_equity(ctx, sig),
        "E1": F.s_equity(ctx, sig, ("SPY",)),
        "R": F.s_risk(ctx),
        "M": F.s_mom(ctx),
        "H": F.s_ml(ctx, {"avg|rank": ml}, targets=("rank",)),
        "O": F.s_opt(ctx, ml),
    }


def finalists(S):
    mean = lambda ks: sum(S[k] for k in ks) / len(ks)
    return {
        "1 Mix of four (recommended)": mean("ERMH"),
        "2 Growth: equity regime, S&P + Nasdaq": S["E"],
        "3 Equity regime, S&P only": S["E1"],
        "4 Mix without machine learning": mean("ERM"),
        "5 Atlas optimiser with new views": S["O"],
        "6 Growth mix: half equity regime": (S["E"] * 3 + S["R"] + S["M"] + S["H"]) / 6,
    }
