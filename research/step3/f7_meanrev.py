"""Family 7: mean reversion (Chan ch. 3-4, course session 10), long only.

(a) cross-sectional: hold the ETFs that lagged their peers over the last
    1-4 weeks, only among those in an uptrend;
(b) z-score dips on one ETF: fully invested in cash otherwise;
(c) ratio pairs: tilt between two related ETFs against the z-score of
    their log-price ratio."""
import itertools
import numpy as np, pandas as pd
import blocks as B, f2_risk as F2, lib

c = B.Ctx(); rows, rets = [], []
def add(name, w, **k):
    x, to = c.sim(w); rows.append({"kind": name, **k, **lib.score(x, c.rf), "to": to.loc[lib.SEL_START:].sum() / 14})
    rets.append(x.loc[lib.SEL_START:].to_numpy(np.float32))
P = c.p
for uni, lb, k, tr in itertools.product(("div13", "multi9", "core5"), (5, 10, 20), (1, 2, 3), ("none", "sma200", "12m", "t2")):
    n = B.UNIVERSES[uni]
    past = (P / P.shift(lb) - 1).loc[c.dates, n] / c.r[n].rolling(63).std().loc[c.dates]
    past = past.where(c.trend(tr)[n] > .5)
    w = (past.rank(axis=1, method="first") <= k) / k
    add("xs_reversal", B.fill_cash(w.astype(float)), uni=uni, lb=lb, k=k, trend=tr)
for a, lb, z0, tr in itertools.product(("SPY", "QQQ", "EFA", "IWM"), (10, 20, 50), (-1, -1.5, -2), ("none", "sma200")):
    q = np.log(P[a]); z = (q - q.rolling(lb).mean()) / q.rolling(lb).std()
    st = pd.Series(np.where(z < z0, 1.0, np.where(z > 0, 0.0, np.nan)), z.index).ffill().fillna(0.0).loc[c.dates]
    w = pd.DataFrame({a: st * c.trend(tr)[a]}); add("dip", B.fill_cash(w), uni=a, lb=lb, k=z0, trend=tr)
for (a, b), lb, g in itertools.product((("GLD", "SLV"), ("SPY", "EFA"), ("EFA", "VWO"), ("SPY", "IWM"), ("TLT", "IEF"), ("LQD", "HYG")), (20, 60, 120), (.25, .5)):
    q = np.log(P[a] / P[b]); z = ((q - q.rolling(lb).mean()) / q.rolling(lb).std()).loc[c.dates].fillna(0)
    wa = (0.5 - g * z / 2).clip(0, 1); add("pair", pd.DataFrame({a: wa, b: 1 - wa}), uni=a + "/" + b, lb=lb, k=g, trend="none")
d = pd.DataFrame(rows); d.to_pickle("/home/user/research/f7.pkl"); np.save("/home/user/research/f7_rets.npy", np.array(rets))
m = ["ret", "vol", "sharpe", "dd", "s1", "s2", "score", "to"]
print(len(d)); print(d.groupby(["kind", "trend"])[m].mean().round(3).to_string()); print(d.sort_values("score", ascending=False).head(6).round(3).to_string())
