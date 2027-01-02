"""Step 4 data: one return panel per market, by ROLE, not by ticker.

A strategy only sees roles (broad stocks, long bonds, gold...), so the
same rules run on US funds of the 1970s, on today's US ETFs and on
European, Japanese or Chinese funds. Roles a market lacks are left out.

`build()` writes two files: the open one (US, 1970 to 2021) and the
locked one (everything else), which `load` only returns when
ATLAS_STEP4_FINAL=1 (docs/STEP4_PROTOCOL.md).
"""
from __future__ import annotations

import io
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from atlas import regional

S4 = Path(os.environ.get("S4_DIR", "/home/user/s4"))
ETF_START = pd.Timestamp("2006-01-03")
TRAIN_END = pd.Timestamp("2021-12-31")
END = pd.Timestamp("2026-12-30")
ROLES = ("EQ TECH SMALL INTL EM REIT SFIN SENE SHLT SDIS SSTA SMAT SUTL "
         "LTB MTB STB CORP HY TIPS GOLD CMDTY CASH").split()
STOCKS = "EQ TECH SMALL INTL EM REIT SFIN SENE SHLT SDIS SSTA SMAT SUTL".split()
US_ETF = dict(EQ="SPY", TECH="QQQ", SMALL="IWM", INTL="EFA", EM="EEM",
              REIT="VNQ", SFIN="XLF", SENE="XLE", SHLT="XLV", SDIS="XLY",
              SSTA="XLP", SMAT="XLB", SUTL="XLU", LTB="TLT", MTB="IEF",
              STB="SHY", CORP="LQD", HY="HYG", TIPS="TIP", GOLD="GLD",
              CMDTY="DBC")
US_FUND = dict(EQ="VFINX", INTL="VWIGX", EM="VEIEX", REIT="FRESX",
               SFIN="FIDSX", SENE="VGENX", SHLT="VGHCX", SDIS="FSRPX",
               SSTA="FDFAX", SMAT="FSCHX", SUTL="FKUTX", CORP="VWESX")
EU = dict(EQ="EXSA.DE", TECH="EXV3.DE", SMALL="EXSE.DE", REIT="IQQP.DE",
          SFIN="EXV1.DE", SENE="EXH1.DE", SHLT="EXV4.DE", SDIS="EXV5.DE",
          SSTA="EXH3.DE", SMAT="EXV6.DE", SUTL="EXH9.DE", LTB="IBCL.DE",
          MTB="IBCM.DE", STB="DBXP.DE", CORP="IBCS.DE", HY="EUNW.DE",
          TIPS="IBCI.DE", GOLD="4GLD.DE", CMDTY="EXXY.DE")
JP = dict(EQ="1305.T", TECH="1625.T", REIT="1343.T", SFIN="1615.T",
          SENE="1618.T", SHLT="1621.T", SDIS="1622.T", SSTA="1617.T",
          SMAT="1620.T", SUTL="1627.T", GOLD="1540.T", CMDTY="1671.T")
CN = dict(EQ="510300.SS", TECH="159915.SZ", SMALL="510500.SS",
          MTB="511010.SS", CORP="511220.SS", GOLD="518880.SS")


@dataclass
class DS:
    """One market. `r`: daily returns by role (NaN before a fund exists);
    `rf`: daily cash return; `macro`: daily series, as known that day."""
    name: str
    r: pd.DataFrame
    rf: pd.Series
    macro: pd.DataFrame


def yahoo(t: str, col: str = "adj") -> pd.Series:
    p = S4 / "raw" / f"{t}.parquet"
    if p.exists():
        return pd.read_parquet(p)[col]
    raw = regional.data.RAW_DIR / f"prices_{t}_2010-01-01_latest_20270101.parquet"
    return pd.read_parquet(raw).iloc[:, 0]


def fred(s: str) -> pd.Series:
    d = pd.read_csv(S4 / "fred" / f"{s}.csv", index_col=0, parse_dates=True)
    return pd.to_numeric(d.iloc[:, 0], errors="coerce").dropna()


def gold_usd() -> pd.Series:
    """Daily gold in dollars: Frankfurt fixing until 1998, monthly averages
    joined by straight lines for 1999 to August 2000, then futures."""
    def bbk(name):
        d = pd.read_csv(S4 / name, skiprows=1, header=None, usecols=[0, 1],
                        names=["d", "v"], encoding="utf-8-sig")
        d["d"] = pd.to_datetime(d.d, errors="coerce", format="%Y-%m-%d")
        s = d.dropna(subset=["d"]).set_index("d").v
        return pd.to_numeric(s, errors="coerce").dropna()
    usd = bbk("gold_dem.csv") / bbk("usddem.csv") * 0.0311034768
    usd = usd.dropna()
    m = pd.read_csv(S4 / "gold_monthly.csv", index_col=0)["Price"]
    m.index = pd.to_datetime(m.index) + pd.Timedelta(days=14)
    gc = yahoo("GC=F")
    m = m.loc["1999-01":"2000-07"]
    joined = pd.concat([usd.loc[:"1998-12-30"], m, gc.loc["2000-08-29":]])
    days = pd.bdate_range(joined.index[0], joined.index[-1])
    return joined.reindex(joined.index.union(days)).interpolate("time")


def macro_panel(index: pd.DatetimeIndex, lag_days: int = 0) -> pd.DataFrame:
    """US economic and rate series, dated when they were published.
    Monthly figures count from the 10th (jobs) or 20th (prices) of the
    following month; only series with small revisions are used."""
    def month(s, day):
        s = s.copy()
        s.index = s.index + pd.DateOffset(months=1) + pd.Timedelta(days=day - 1)
        return s
    un = fred("UNRATE")
    cl = fred("ICSA")
    cpi = fred("CPIAUCSL")
    spread = fred("BAA") - fred("AAA")
    d10, d1 = fred("DGS10"), fred("DGS1")
    cols = {
        "unrate_gap": month(un - un.rolling(12).mean(), 10),
        "claims_gap": (cl.rolling(4).mean() / cl.rolling(52).mean() - 1).rename(
            lambda d: d + pd.Timedelta(days=6)),
        "infl": month(cpi.pct_change(12), 20),
        "infl_chg": month(cpi.pct_change(12).diff(6), 20),
        "baa_aaa_gap": month(spread - spread.rolling(12).mean(), 1),
        "curve": (d10 - d1).dropna(),
        "rate_chg": d1.diff(252),
    }
    out = {}
    for k, s in cols.items():
        s = s.dropna()
        s.index = s.index + pd.Timedelta(days=lag_days)
        s = s[~s.index.duplicated(keep="last")]
        out[k] = s.reindex(s.index.union(index)).ffill().loc[index]
    return pd.DataFrame(out)


def rets(p: pd.Series, cal: pd.DatetimeIndex) -> pd.Series:
    p = p.reindex(p.index.union(cal)).ffill().loc[cal]
    return p.pct_change(fill_method=None)


def us() -> DS:
    cal = yahoo("^GSPC").loc["1969-12-31":END].index
    tb = fred("DTB3") / 100.0
    rate = tb.reindex(tb.index.union(cal)).ffill().loc[cal]
    gap = cal.to_series().diff().dt.days.fillna(1)
    rf = rate.shift(1).bfill() * gap / 365.0

    old = {k: rets(yahoo(t), cal) for k, t in US_FUND.items()}
    sh = pd.read_csv(S4 / "shiller.csv", index_col=0, parse_dates=True)
    dy = (sh["Dividend"] / sh["SP500"]).replace(0, np.nan).ffill()
    dy = dy.reindex(dy.index.union(cal)).ffill().loc[cal]
    gspc = rets(yahoo("^GSPC"), cal) + dy * gap / 365.0
    # Yahoo misses this fund's capital gains before 1988: index plus dividends
    old["EQ"] = old["EQ"].where(cal > "1987-12-31", gspc)
    ndx, comp = rets(yahoo("^NDX"), cal), rets(yahoo("^IXIC"), cal)
    old["TECH"] = ndx.where(cal > "1985-10-01", comp)
    old["SMALL"] = rets(yahoo("^RUT"), cal) + 0.013 * gap / 365.0
    d20 = fred("DGS20")
    d30 = fred("DGS30")
    hole = d20.index.to_series().diff().dt.days.idxmax()   # 1987 to 1993
    before = d20.index[d20.index.get_loc(hole) - 1]
    long = pd.concat([d20.loc[:before], d30.loc[before + pd.Timedelta(days=1):hole - pd.Timedelta(days=1)], d20.loc[hole:]])
    bonds = {"LTB": (long, 20), "MTB": (fred("DGS10"), 10), "STB": (fred("DGS2"), 2)}
    for k, (y, n) in bonds.items():
        b = (1 + regional.par_bond_returns(y.loc["1969":] / 100.0, n, 0.0015)).cumprod()
        old[k] = rets(b, cal)
    old["GOLD"] = rets(gold_usd(), cal) - 0.004 * gap / 365.0
    old["CMDTY"] = rets(yahoo("^SPGSCI"), cal) + rf - 0.0085 * gap / 365.0
    old = pd.DataFrame(old)
    new = pd.DataFrame({k: rets(yahoo(t), cal) for k, t in US_ETF.items()})
    early = pd.Series(cal < ETF_START, cal)
    r = old.reindex(columns=ROLES)
    r = r.where(early, new.reindex(columns=ROLES), axis=0)
    for k in ("CMDTY",):                # DBC starts a month after the cut
        r[k] = r[k].fillna(old[k])
    r["CASH"] = rf
    return DS("us", r.iloc[1:], rf.iloc[1:], macro_panel(cal).iloc[1:])


def other(name: str, funds: dict, rate: pd.Series, lag: int, jgb=None) -> DS:
    cal = yahoo(funds["EQ"]).loc[:END].index
    fixes = regional.load_regional_config()["price_fixes"]
    px = pd.DataFrame({t: yahoo(t) for t in funds.values()})
    px = regional.fix_prices(px, fixes)
    r = pd.DataFrame({k: rets(px[t].dropna(), cal) for k, t in funds.items()})
    for k, n in (jgb or {}).items():
        b = (1 + regional.par_bond_returns(JGB[n], n, 0.001)).cumprod()
        r[k] = rets(b, cal)
    rate = rate.reindex(rate.index.union(cal)).ffill().loc[cal]
    rf = regional.cash_returns(rate, cal)
    r["CASH"] = rf
    r = r.reindex(columns=[c for c in ROLES if c in r])
    return DS(name, r.iloc[1:], rf.iloc[1:], macro_panel(cal, 1).iloc[1:])


JGB = None


def build() -> None:
    global JGB
    sys.path.insert(0, str(regional.data.PROJECT_ROOT / "scripts"))
    import build_regional as br
    rcfg = regional.load_regional_config()
    JGB = br.load_jgb(rcfg)
    u = us()
    cut = DS("us", u.r.loc[:TRAIN_END], u.rf.loc[:TRAIN_END], u.macro.loc[:TRAIN_END])
    pd.to_pickle(cut, S4 / "open.pkl")
    R = {k: br.load_rate(rcfg["markets"][k], rcfg) for k in ("europe", "japan", "china")}
    pd.to_pickle({
        "us": u,
        "europe": other("europe", EU, R["europe"], 1),
        "japan": other("japan", JP, R["japan"], 1, {"LTB": 20, "MTB": 10, "STB": 2}),
        "china": other("china", CN, R["china"], 1),
    }, S4 / "locked.pkl")


def load(market: str = "us", final: bool = False) -> DS:
    # the files were written by this module run as a script
    sys.modules["__main__"].DS = DS
    if not final:
        assert market == "us"
        return pd.read_pickle(S4 / "open.pkl")
    if os.environ.get("ATLAS_STEP4_FINAL") != "1":
        raise PermissionError("the last test is locked")
    return pd.read_pickle(S4 / "locked.pkl")[market]


if __name__ == "__main__":
    build()
    d = load()
    print(d.r.index[[0, -1]], d.macro.iloc[[300, -1]].round(3).T)
    for a, b in [("1973", "1989"), ("1990", "2006"), ("2008", "2021")]:
        x = d.r.loc[a:b]
        y = (x.index[-1] - x.index[0]).days / 365.25
        t = pd.DataFrame({"from": [str(d.r[c].first_valid_index().date()) for c in x],
                          "ret": ((1 + x).prod() ** (1 / y) - 1).values.round(3),
                          "vol": (x.std() * 252 ** .5).values.round(3),
                          "missing": x.isna().mean().values.round(3),
                          "ac1": [round(x[c].autocorr(), 2) if x[c].notna().sum() > 99 else None for c in x],
                          "worst": x.min().values.round(3), "best": x.max().values.round(3)}, index=x.columns)
        print(a, b); print(t.T.to_string())
