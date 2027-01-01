"""Other horizons and feature sets for the learning models."""
import os, sys
import numpy as np, pandas as pd
import blocks as B, f5_ml as ML, f6_sleeves as F, lib
if __name__ == "__main__":
    c = B.Ctx(); ML.MODELS = ["ridge", "et", "lgbm", "mlp"]; ML.TARGETS = ["rank"]
    P = ML.predictions(c, 2021); name = f"h{ML.FWD}{'_plain' if ML.PLAIN else ''}"
    pd.to_pickle(P, f"/home/user/research/f5_pred_{name}.pkl")
    d = c.dates[c.dates >= "2010"]; rows = {}
    for m in ML.MODELS + ["avg"]:
        q = {f"avg|rank": P[f"{m}|rank"]}
        x, to = c.sim(F.s_ml(c, q, targets=("rank",)).loc[d])
        rows[f"{name} {m}"] = {**lib.score(x, c.rf, pd.Timestamp("2010-02-01"), pd.Timestamp("2016-01-01")), "to": to["2010":].sum() / 12}
    print(pd.DataFrame(rows).T.round(3).to_string(), flush=True)
