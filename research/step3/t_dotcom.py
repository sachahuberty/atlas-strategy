"""Independent check of the stock-market regime signals on 2001-2007, a
period no other step 3 run uses. Daily S&P 500 and Nasdaq Composite price
indices for 1999-2018 ship with the `arch` package. Models are trained
from 1999 on and refitted each January, as in the main study."""
import itertools, sys, warnings
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
import blocks as B, lib, regimes, jump
warnings.filterwarnings("ignore")
D = "/home/user/research/archpkg/arch/data/"


class Mini:
    trend = B.Ctx.trend
    mom = B.Ctx.mom

    def __init__(self):
        g = lambda n: pd.read_csv(f"{D}{n}/{n}.csv.gz", parse_dates=["Date"]).set_index("Date")["Adj Close"]
        p = pd.DataFrame({"SPY": g("sp500"), "QQQ": g("nasdaq")})
        self.r = p.loc[:"2007-12-31"].pct_change(fill_method=None).iloc[1:]
        f = pd.read_csv(f"{D}frenchdata/frenchdata.csv.gz")
        f.index = pd.PeriodIndex(f.iloc[:, 0].astype(str).str[:7].str.replace("/", "-"), freq="M") if "-" in str(f.iloc[0, 0]) or "/" in str(f.iloc[0, 0]) else pd.PeriodIndex(pd.to_datetime(f.iloc[:, 0].astype(str), format="%Y%m"), freq="M")
        rf = f["RF"].reindex(self.r.index.to_period("M")).to_numpy() / 100 / 21
        self.rf = pd.Series(rf, self.r.index).ffill()
        for c in ("IEF", "LQD", "HYG"):
            self.r[c] = np.nan
        self.r["BIL"] = self.rf
        q = (1 + self.r.fillna(0)).cumprod()
        self.p = q.where(self.r.notna().cummax())
        self.cashnav = (1 + self.rf).cumprod()
        self.cols = list(self.r.columns)
        self.dates = lib.decision_dates(self.r, "2000-12-25")
        self._sig = {}


def signals(c):
    d = c.dates
    f = regimes.features(c)
    o = {"none": pd.Series(1.0, d)}
    for k in ("sma200", "vsma", "12m", "blend", "blend_slow"):
        o[k] = c.trend(k)["SPY"]
    x = f["sma200"]
    o["sma200band"] = pd.Series(np.where(x > .02, 1., np.where(x < -.02, 0., np.nan)), x.index).ffill().loc[d]
    v = f["vol1"]
    o["lowvol"] = (v < v.expanding(252).quantile(.8)).astype(float).loc[d]
    o["jump"] = jump.signal(c.r["SPY"], c.rf, d, 50.).fillna(1.)
    o["hmm4"] = regimes.hmm_signal(c); o["hmm2"] = regimes.hmm_signal(c, 2, ("vol1", "ret1"))
    o["anomaly"] = regimes.ae_ensemble(c)
    o["anom_trend"] = (o["anomaly"] + o["blend"]) / 2
    o["anom_lowvol"] = (o["anomaly"] + o["lowvol"]) / 2
    o["lowvol_trend"] = (o["blend"] + o["lowvol"]) / 2
    o["anom_lv_trend"] = (o["anomaly"] + o["lowvol"] + o["blend"]) / 3
    return o


if __name__ == "__main__":
    regimes.refit_years = lambda c: sorted({d.year for d in c.dates if d.year >= 2001})
    c = Mini(); S = signals(c); pd.to_pickle(S, "/home/user/research/sig_dotcom.pkl")
    a, m, b = (pd.Timestamp(t) for t in ("2001-01-08", "2004-01-01", "2007-12-31"))
    rows = {}
    for eq, (k, s) in itertools.product(("SPY", "QQQ"), S.items()):
        w = pd.DataFrame(0.0, c.dates, c.cols); w[eq] = s; w["BIL"] = 1 - s
        x, to = lib.simulate(w, c.r)
        rows[f"{'S&P' if eq == 'SPY' else 'Nasdaq'} {k}"] = {**lib.score(x, c.rf, a, m, b), "on": s.loc[:b].mean()}
    print(pd.DataFrame(rows).T.round(3).to_string())
