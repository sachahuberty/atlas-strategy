"""The package port must reproduce the research weights exactly."""
import sys, time
import numpy as np, pandas as pd
import blocks as B, finalists as FN, lib
from atlas import data, sleeves, sleeve_models as SM
cfg = data.load_config(); c = B.Ctx(); sig, P = pd.read_pickle("/home/user/research/final_sel_inputs.pkl")
S = FN.sleeves(c, sig, P); import f6_sleeves as F
t = time.time(); W = sleeves.sleeve_weights(c.r, c.dates, cfg, sig["anomaly"], F.ml_score(c, P)); print("sleeves", round(time.time() - t, 1), "s")
d = c.dates[c.dates >= "2010"]
for a, b in zip("ERMH", ("equity", "risk", "momentum", "forecast")):
    print(b, float((S[a].loc[d] - W[b].loc[d]).abs().max().max()), float(W[b].loc[d].min().min()), float((W[b].loc[d].sum(axis=1) - 1).abs().max()))
if "--models" in sys.argv:
    t = time.time(); n = SM.normality(c.r, c.dates, cfg); print("normality diff", float((n - sig["anomaly"]).abs().max()), round(time.time() - t, 1), "s")
    t = time.time(); f = SM.forecasts(c.r, c.rf, c.dates, c.buckets, cfg, workers=4); g = F.ml_score(c, P)
    print("forecast diff", float((f - g).abs().max().max()), round(f.corrwith(g).mean(), 4), round(time.time() - t, 1), "s")
