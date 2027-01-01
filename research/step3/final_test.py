"""The 2022-2026 test. Runs the frozen finalists once.

    ATLAS_STEP3_TEST=1 python final_test.py      # test
    python final_test.py                         # selection period only
"""
import json, os, sys
import numpy as np, pandas as pd
import blocks as B, f5_ml as ML, finalists as FN, lib, regimes

TEST = os.environ.get("ATLAS_STEP3_TEST") == "1"
OUT = "/home/user/research/final_" + ("test" if TEST else "sel")


def preds(ctx):
    last = ctx.dates[-1].year
    out = []
    for h, plain in FN.HORIZONS:
        ML.FWD, ML.PLAIN, ML.TARGETS = h, plain, ["rank"]
        ML.MODELS = FN.MODELS
        out.append(ML.predictions(ctx, last))
    return out


if __name__ == "__main__":
    c = B.Ctx(allow_test=TEST)
    f = OUT + "_inputs.pkl"
    if os.path.exists(f):
        sig, P = pd.read_pickle(f)
        for p in P:     # same scale whatever the end date of the data
            m = [k for k in p if not k.startswith("avg")]
            p["avg|rank"] = sum(p[k] / p[k].loc[:"2021-12-31"].stack().std() for k in m) / len(m)
    else:
        sig, P = regimes.all_signals(c), preds(c)
        pd.to_pickle((sig, P), f)
    S = FN.sleeves(c, sig, P)
    W = {**FN.finalists(S), **({f"sleeve {k}": v for k, v in S.items()} if "--sleeves" in sys.argv else {})}
    d = c.dates[c.dates >= "2010"]
    a, b = (lib.TEST_START, lib.TEST_END) if TEST else (pd.Timestamp("2010-02-01"), lib.IS_END)
    rows, daily = {}, {}
    for k, w in W.items():
        x, to = c.sim(w.loc[d]); daily[k] = x
        h, _ = c.sim(w.loc[d], cost_bps=30, lag=1)
        rows[k] = {**lib.stats(x, c.rf, a, b), "turnover": to.loc[a:b].sum() / ((b - a).days / 365.25),
                   "hard_ret": lib.stats(h, c.rf, a, b)["ret"], "hard_sharpe": lib.sharpe(h.loc[a:b], c.rf)}
    daily["SPY"] = c.r["SPY"]; rows["SPY"] = lib.stats(c.r["SPY"], c.rf, a, b)
    perm = pd.DataFrame(0.25, c.dates, ["SPY", "TLT", "GLD", "BIL"]); x, _ = c.sim(perm.loc[d]); daily["Permanent"] = x; rows["Permanent"] = lib.stats(x, c.rf, a, b)
    t = pd.DataFrame(rows).T
    print(t.round(3).to_string())
    pd.DataFrame(daily).loc["2010-02-01":].to_pickle(OUT + "_daily.pkl"); pd.to_pickle(W, OUT + "_weights.pkl"); t.to_csv(OUT + ".csv")
    y = pd.DataFrame(daily).loc[a:b]; print(y.groupby(y.index.year).apply(lambda q: (1 + q).prod() - 1).round(3).T.to_string())
