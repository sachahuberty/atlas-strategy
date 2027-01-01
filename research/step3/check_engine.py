"""The fast engine must match atlas.backtest.run exactly."""
import numpy as np
import pandas as pd

import lib
from atlas import backtest, data

r, rf, buckets = lib.load()
cfg = data.load_config()
x = r.loc["2018":"2019"].fillna(0.0)
rng = np.random.default_rng(0)
d = lib.decision_dates(x, "2018-01-01")
t = pd.DataFrame(rng.dirichlet(np.ones(x.shape[1]) * 0.3, len(d)), d, x.columns)
for cap in (0.02, 0.3, 1.0):
    cfg["rebalance"]["max_weekly_turnover"] = cap
    ref = backtest.run(lambda a, w: t.loc[a], x, cfg)
    got, turn = lib.simulate(t, x, cap=cap)
    print(cap, (got - ref.daily_returns).abs().max(),
          (turn.reindex(ref.turnover.index) - ref.turnover).abs().max())
print(r.index[[0, -1]], r.isna().sum().sum())
spy = lib.simulate(pd.DataFrame({"SPY": 1.0}, index=lib.decision_dates(r)), r)[0]
print("SPY", lib.score(spy, rf))
print("SPY 2010", lib.score(spy, rf, pd.Timestamp("2010-01-01"), pd.Timestamp("2016-01-01")))
