"""Run Atlas, unchanged, on other markets and compare it with each
local index (docs/REGIONAL_PROTOCOL.md).

    python scripts/build_regional.py --market europe   # about 10 minutes
    python scripts/build_regional.py --market us_check # pipeline check

Writes reports/regional/<market>.json and <market>_curves.csv. Funds
are downloaded once and cached in data/raw/.
"""
from __future__ import annotations

import argparse
import io
import json
import time
import urllib.request

import pandas as pd

from atlas import backtest, data, regional, reporting

OUT = data.PROJECT_ROOT / "reports" / "regional"


def _fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def _cached_text(name: str, url: str) -> str:
    path = data.RAW_DIR / name
    if not path.exists():
        path.write_bytes(_fetch(url))
    return path.read_text(encoding="latin1")


def load_prices(tickers: list[str], rcfg: dict) -> pd.DataFrame:
    """One fund at a time: Yahoo refuses large batches of these."""
    start, end = rcfg["price_start"], pd.Timestamp(rcfg["end_date"])
    columns = {}
    for ticker in tickers:
        found = reporting._find_cached("prices", f"{ticker}_{start}_latest", end)
        if found is None:
            data.download_prices([ticker], start=start)
            time.sleep(0.5)
            found = reporting._find_cached(
                "prices", f"{ticker}_{start}_latest", end
            )
        if found is None:
            raise RuntimeError(f"No complete price history for {ticker}")
        columns[ticker] = found[1].iloc[:, 0]
    return pd.DataFrame(columns).sort_index()


def load_rate(market: dict, rcfg: dict) -> pd.Series:
    """Local short-term rate as a decimal. Monthly averages are used from
    the following month, when they are known."""
    series = market["risk_free"]["fred_series"]
    text = _cached_text(f"fred_{series}.csv", rcfg["fred_url"] + series)
    table = pd.read_csv(io.StringIO(text), index_col=0, parse_dates=True)
    rate = pd.to_numeric(table.iloc[:, 0], errors="coerce").dropna() / 100.0
    lag = pd.DateOffset(months=market["risk_free"]["lag_months"])
    rate.index = rate.index + lag
    return rate


def load_jgb(rcfg: dict) -> pd.DataFrame:
    """Daily yields (decimal), one column per maturity in years."""
    text = _cached_text("mof_jgb_yields.csv", rcfg["jgb"]["url"])
    table = pd.read_csv(io.StringIO(text), skiprows=1, na_values="-")
    table.index = pd.to_datetime(table.pop("Date"), errors="coerce")
    table = table[table.index.notna()].apply(pd.to_numeric, errors="coerce")
    table.columns = [int(c.strip().rstrip("Y")) for c in table.columns]
    return table / 100.0


def load_market(key: str, cfg: dict, rcfg: dict):
    if key == "us_check":
        market = {
            "name": "United States", "index_ticker": "SPY",
            "index_name": "S&P 500", "currency": "USD",
            "report_start": "2014-01-01",
            "windows": {"full": ["2014-01-01", rcfg["end_date"]],
                        "2014_2021": ["2014-01-01", "2021-12-31"],
                        "2022_on": ["2022-01-01", rcfg["end_date"]]},
        }
        return market, reporting.load_snapshot(cfg)
    market = rcfg["markets"][key]
    prices = load_prices(regional.listed_tickers(market), rcfg)
    needs_jgb = any(
        t.startswith(regional.JGB_PREFIX) for t in market["universe"]
    )
    return market, regional.build_snapshot(
        market, prices, load_rate(market, rcfg),
        load_jgb(rcfg) if needs_jgb else None, rcfg,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--market", required=True)
    args = parser.parse_args()
    cfg, rcfg = data.load_config(), regional.load_regional_config()
    posture_cfg = data.load_config(
        data.PROJECT_ROOT / "config" / "regime_posture.yaml"
    )
    market, snapshot = load_market(args.market, cfg, rcfg)
    results, info = regional.run_market(cfg, posture_cfg, market, snapshot)

    stats = {
        window: {
            name: regional.window_stats(
                r.daily_returns, snapshot.rf_series, *bounds
            )
            for name, r in results.items()
        }
        for window, bounds in market["windows"].items()
    }
    full = market["windows"]["full"]
    atlas = results["atlas"]
    extra = regional.stress_costs(results, rcfg["stress_cost_multiplier"])
    record = {
        "market": market["name"], "index": market["index_name"],
        "currency": market["currency"], "funds": len(snapshot.tickers),
        "run": info, "windows": stats,
        "stressed_costs_full": {
            name: regional.window_stats(r, snapshot.rf_series, *full)
            for name, r in extra.items()
        },
        "atlas_vs_index": reporting.paired_test(
            atlas.daily_returns, results["index"].daily_returns, *full
        ),
        "atlas_vs_permanent": reporting.paired_test(
            atlas.daily_returns, results["permanent"].daily_returns, *full
        ),
        "class_weights_mean": (
            atlas.weights.loc[full[0]:full[1]]
            .T.groupby(snapshot.class_bucket).sum().T.mean().to_dict()
        ),
        "mean_weekly_turnover": float(
            atlas.turnover.loc[full[0]:full[1]].mean()
        ),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{args.market}.json").write_text(
        json.dumps(record, indent=2, default=float) + "\n"
    )
    daily = pd.DataFrame({k: r.daily_returns for k, r in results.items()})
    growth = (1.0 + daily.loc[full[0]:full[1]]).cumprod()
    weeks = sorted(backtest.week_end_dates(growth.index))
    growth.loc[weeks].to_csv(
        OUT / f"{args.market}_curves.csv", float_format="%.5f",
        index_label="date",
    )
    print(f"{args.market}: done", flush=True)


if __name__ == "__main__":
    main()
