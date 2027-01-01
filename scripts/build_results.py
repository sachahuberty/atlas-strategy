"""Build the canonical backtest results for the CURRENT config.

Runs the exact live strategy, the six classical benchmarks and a
buy-and-hold market ETF on one fixed data snapshot, and writes
`reports/results/summary.json`, `equity_curves.csv` (weekly, for the
dashboard), `gate_census.csv` and `regime_timeline.csv`. Takes roughly 15 minutes on a laptop (weekly HMM
fits). All logic lives in `atlas.reporting`.

2022 onward is a contaminated development set, not a clean test (see
docs/RESELECTION.md): use these numbers to describe the strategy, never
to choose a setting.

    python scripts/build_results.py [--market-ticker SPY]
"""
from __future__ import annotations

import argparse
import json

import pandas as pd

from atlas import backtest, data, live, meanreversion, reporting

REPORT_START = "2014-01-01"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--market-ticker", default="SPY")
    args = parser.parse_args()

    cfg = data.load_config()
    posture_cfg = data.load_config(
        data.PROJECT_ROOT / "config" / "regime_posture.yaml"
    )
    snapshot = reporting.load_snapshot(cfg)
    is_end = pd.Timestamp(cfg["general"]["is_end_date"])
    eligible = meanreversion.hit_rate_eligible_tickers(
        snapshot.prices.loc[:is_end], cfg
    )

    # Start one lookback early so the first reported week is fully warm.
    start = snapshot.returns.index.searchsorted(pd.Timestamp(REPORT_START))
    buffer = cfg["optimization"]["lookback_days"]
    returns = snapshot.returns.iloc[max(0, start - buffer):]

    atlas_fn, bl_log, anomaly_log = reporting.current_strategy_with_logs(
        cfg, posture_cfg, snapshot.class_bucket, snapshot.rf_series, eligible
    )
    strategies = {"atlas": atlas_fn}
    strategies.update(
        reporting.benchmark_strategies(
            cfg, snapshot.class_bucket, snapshot.returns, is_end
        )
    )
    market = pd.Series(0.0, index=returns.columns)
    market[args.market_ticker] = 1.0
    market_key = f"buy_and_hold_{args.market_ticker}"
    strategies[market_key] = lambda as_of, window: market

    results = {}
    for name, fn in strategies.items():
        results[name] = backtest.run(fn, returns, cfg)
        print(f"{name}: done", flush=True)

    end = str(snapshot.snapshot_date.date())
    windows = {
        "in_sample_2014_2021": (REPORT_START, str(is_end.date())),
        "development_2022_on": (
            str((is_end + pd.Timedelta(days=1)).date()), end
        ),
        "full": (REPORT_START, end),
    }
    summary = reporting.build_summary(
        results,
        snapshot.rf_series,
        windows,
        provenance={
            "snapshot_date": end,
            "price_cache_file": snapshot.price_cache_file,
            "macro_cache_file": snapshot.macro_cache_file,
            "config_hash": live._config_hash(cfg),
        },
    )
    for name, (a, b) in windows.items():
        summary["windows"][name]["paired_atlas_vs_market"] = (
            reporting.paired_test(
                results["atlas"].daily_returns,
                results[market_key].daily_returns, a, b,
            )
        )

    out = data.PROJECT_ROOT / "reports" / "results"
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    reporting.weekly_curves_df(
        {"atlas": results["atlas"], "permanent": results["permanent"],
         "sixty_forty": results["sixty_forty"],
         args.market_ticker.lower(): results[market_key]},
        REPORT_START,
    ).to_csv(out / "equity_curves.csv", float_format="%.5f")
    in_report = {
        d: v for d, v in bl_log.items() if d >= pd.Timestamp(REPORT_START)
    }
    reporting.gate_census_df(in_report).to_csv(out / "gate_census.csv")
    reporting.regime_timeline_df(in_report, anomaly_log).to_csv(
        out / "regime_timeline.csv"
    )


if __name__ == "__main__":
    main()
