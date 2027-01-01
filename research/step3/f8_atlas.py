"""Family 8: the current Atlas engine (regime views + Black-Litterman +
utility gate + anomaly override) with other hyperparameters, 2014-2021."""
import copy, itertools, sys
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
sys.path.insert(0, "/home/user/atlas-strategy/scripts")
import step2_select as S2
from atlas import backtest, overlays, reporting, reselection

CAPS = [0.20, 0.35, 0.50]
GRID = list(itertools.product([0.02, 0.05, 0.10, 0.25, 1.0], [False, True],
                              ["acwi", "sixty_forty"], [0.5, 1.0, 2.0]))


def _shared(a):
    cap, dates = a
    cfg, pc, returns, rf, buckets, el = S2.load()
    cfg = copy.deepcopy(cfg); cfg["modules"]["anomaly_override"] = False
    cfg["constraints"]["per_asset_cap"] = cap
    return cap, reselection.build_shared_caches(dates, returns, buckets, cfg, pc,
                                                cfg["regimes"]["market_ticker"], rf, el)


def _eval(a):
    cap, (to, trend, proxy, ra) = a
    cfg, _, returns, rf, buckets, _ = S2.load()
    c = copy.deepcopy(cfg)
    c["constraints"]["per_asset_cap"] = cap
    c["rebalance"]["max_weekly_turnover"] = to
    c["overlays"]["trend_filter"]["enabled"] = trend
    if proxy != "acwi":
        c["black_litterman"]["market_proxy"] = proxy
    c["black_litterman"]["risk_aversion_for_utility_gate"] *= ra
    books = {d: S2.target_book(e, FLAGS[d], c, buckets) for d, e in SHARED[cap].items()}
    res = backtest.run(overlays.with_risk_overlays(lambda d, w: books[d], c, buckets), returns, c)
    x = res.daily_returns
    m = reporting.window_metrics(x, rf, S2.REPORT_START, x.index[-1])
    h1 = reporting.window_metrics(x, rf, S2.REPORT_START, "2017-12-31")["excess_sharpe"]
    h2 = reporting.window_metrics(x, rf, "2018-01-01", x.index[-1])["excess_sharpe"]
    return {"cap": cap, "turnover": to, "trend": trend, "proxy": proxy, "ra": ra, **m, "h1": h1, "h2": h2}


if __name__ == "__main__":
    cfg, _, returns, rf, buckets, _ = S2.load()
    dates = sorted(backtest.week_end_dates(returns.index))
    with ProcessPoolExecutor(4) as ex:
        fl = ex.submit(S2._anomaly_flags, dates)
        res = list(ex.map(_shared, [(cap, dates[i::4]) for cap in CAPS for i in range(4)]))
        FLAGS = fl.result()
    SHARED = {cap: {} for cap in CAPS}
    for cap, d in res:
        SHARED[cap].update(d)
    SHARED = {k: {d: v[d] for d in dates} for k, v in SHARED.items()}
    with ProcessPoolExecutor(4) as ex:
        d = pd.DataFrame(ex.map(_eval, [(cap, g) for cap in CAPS for g in GRID]))
    d.to_pickle("/home/user/research/f8.pkl"); print(len(d), flush=True)
