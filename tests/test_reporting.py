"""Tests for reporting.py (deliverables task, Phase 1): the canonical
results build's pure-computation pieces. Strategy construction tests
use a real, shrunk-lookback config on synthetic data with the anomaly
override OFF (same offline-and-fast convention as test_live.py); the
real current-config run (anomaly ON, real market data) is exercised
by `scripts/build_results.py`, not by this test suite.
"""

import copy
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from atlas import backtest, data, reporting


BUCKETS = {
    "EQ1": "equity", "EQ2": "equity",
    "FI1": "fixed_income", "FI2": "fixed_income",
    "CO1": "commodity", "CA1": "cash",
}


def _small_cfg():
    cfg = copy.deepcopy(data.load_config())
    cfg["regimes"]["market_ticker"] = "EQ1"
    cfg["regimes"]["hmm"]["n_states"] = 2
    cfg["regimes"]["hmm"]["lookback_days"] = 120
    cfg["regimes"]["hmm"]["vol_window_days"] = 5
    cfg["optimization"]["lookback_days"] = 120
    cfg["meanreversion"]["lookback_days"] = 20
    cfg["meanreversion"]["adf_lookback_days"] = 40
    cfg["general"]["is_end_date"] = "2021-12-31"
    cfg["modules"]["anomaly_override"] = False
    return cfg


def _synthetic_returns(n=260, seed=7):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2021-06-01", periods=n)
    vol = {
        "equity": 0.012, "fixed_income": 0.004,
        "commodity": 0.014, "cash": 0.0005,
    }
    mu = {
        "equity": 0.0004, "fixed_income": 0.0001,
        "commodity": 0.0003, "cash": 8e-5,
    }
    cols = {}
    for t, b in BUCKETS.items():
        cols[t] = rng.normal(mu[b], vol[b], n)
    return pd.DataFrame(cols, index=dates)


# --------------------------------------------------------------------- #
# weekly_returns
# --------------------------------------------------------------------- #
def test_weekly_returns_matches_nav_ratio_at_week_ends():
    dates = pd.bdate_range("2024-01-01", periods=15)
    daily = pd.Series(0.001, index=dates)  # constant 0.1%/day
    weekly = reporting.weekly_returns(daily)

    weeks = sorted(backtest.week_end_dates(dates))
    assert list(weekly.index) == weeks
    nav = (1.0 + daily).cumprod()
    expected_last = nav.loc[weeks[-1]] / nav.loc[weeks[-2]] - 1.0
    assert weekly.iloc[-1] == pytest.approx(expected_last)


# --------------------------------------------------------------------- #
# window_metrics
# --------------------------------------------------------------------- #
def test_window_metrics_basic_fields_and_signs():
    dates = pd.bdate_range("2020-01-01", periods=400)
    rng = np.random.default_rng(3)
    daily = pd.Series(rng.normal(0.0005, 0.01, len(dates)), index=dates)
    rf = pd.Series(0.0, index=dates)

    m = reporting.window_metrics(daily, rf, dates[0], dates[-1])
    assert set(
        ["ann_return", "ann_vol", "excess_sharpe", "sharpe_se", "sortino",
         "max_drawdown", "calmar", "hit_rate", "years", "n_days"]
    ).issubset(m.keys())
    assert m["ann_vol"] > 0
    assert m["max_drawdown"] <= 0
    assert m["n_days"] == len(dates)
    # No n_trials passed -> no DSR/PSR fields.
    assert "deflated_sharpe_ratio_weekly" not in m


def test_window_metrics_dsr_only_when_n_trials_given():
    dates = pd.bdate_range("2020-01-01", periods=400)
    rng = np.random.default_rng(4)
    daily = pd.Series(rng.normal(0.0005, 0.01, len(dates)), index=dates)
    rf = pd.Series(0.0, index=dates)

    m = reporting.window_metrics(daily, rf, dates[0], dates[-1], n_trials=171)
    assert "deflated_sharpe_ratio_weekly" in m
    assert "probabilistic_sharpe_ratio_weekly_no_trial_correction" in m
    assert 0.0 <= m["deflated_sharpe_ratio_weekly"] <= 1.0


def test_window_metrics_empty_slice_is_degenerate_not_an_error():
    dates = pd.bdate_range("2020-01-01", periods=20)
    daily = pd.Series(0.001, index=dates)
    rf = pd.Series(0.0, index=dates)
    m = reporting.window_metrics(daily, rf, "2025-01-01", "2025-12-31")
    assert m["n_days"] == 0
    assert m["sharpe_se"] is None


# --------------------------------------------------------------------- #
# paired_test
# --------------------------------------------------------------------- #
def test_paired_test_identical_series_gives_zero_mean_diff():
    dates = pd.bdate_range("2020-01-01", periods=300)
    rng = np.random.default_rng(5)
    daily = pd.Series(rng.normal(0.0003, 0.008, len(dates)), index=dates)
    result = reporting.paired_test(daily, daily, dates[0], dates[-1])
    assert result["mean"] == pytest.approx(0.0, abs=1e-12)
    assert "pvalue" in result and "n" in result


# --------------------------------------------------------------------- #
# class_exposure_df / gate_census_df / regime_timeline_df
# --------------------------------------------------------------------- #
def test_class_exposure_df_sums_by_bucket():
    dates = pd.bdate_range("2024-01-01", periods=2)
    weights = pd.DataFrame(
        {"EQ1": [0.3, 0.2], "EQ2": [0.1, 0.1], "FI1": [0.6, 0.7]},
        index=dates,
    )
    class_bucket = pd.Series(
        {"EQ1": "equity", "EQ2": "equity", "FI1": "fixed_income"}
    )
    out = reporting.class_exposure_df(weights, class_bucket)
    assert out.loc[dates[0], "equity"] == pytest.approx(0.4)
    assert out.loc[dates[0], "fixed_income"] == pytest.approx(0.6)
    assert out.loc[dates[1], "equity"] == pytest.approx(0.3)


def test_gate_census_df_counts_and_fractions():
    bl_log = {
        pd.Timestamp("2024-01-05"): {"gate": {"selected": "black_litterman"}},
        pd.Timestamp("2024-01-12"): {"gate": {"selected": "gmv"}},
        pd.Timestamp("2024-01-19"): {"gate": {"selected": "black_litterman"}},
    }
    out = reporting.gate_census_df(bl_log)
    assert out.loc["black_litterman", "count"] == 2
    assert out.loc["gmv", "count"] == 1
    assert out["fraction"].sum() == pytest.approx(1.0)


def test_regime_timeline_df_joins_bl_and_anomaly_logs_by_date():
    d1, d2 = pd.Timestamp("2024-01-05"), pd.Timestamp("2024-01-12")
    bl_log = {
        d1: {
            "regime": {"posture": "risk_on"},
            "gate": {"selected": "black_litterman", "utility_margin": 0.01},
        },
        d2: {
            "regime": {"posture": "risk_off"},
            "gate": {"selected": "gmv", "utility_margin": None},
        },
    }
    anomaly_log = {
        d1: {
            "active": True, "fired": False,
            "recon_error": 0.5, "threshold": 5.0,
        },
        # d2 missing on purpose -- e.g. insufficient history that week.
    }
    out = reporting.regime_timeline_df(bl_log, anomaly_log)
    assert list(out.index) == [d1, d2]
    assert out.loc[d1, "posture"] == "risk_on"
    assert bool(out.loc[d1, "anomaly_fired"]) is False
    assert bool(out.loc[d2, "anomaly_active"]) is False  # default when missing


# --------------------------------------------------------------------- #
# benchmark_strategies
# --------------------------------------------------------------------- #
def test_benchmark_strategies_produce_valid_weights():
    cfg = _small_cfg()
    returns = _synthetic_returns()
    class_bucket = pd.Series(BUCKETS)
    is_end = pd.Timestamp("2021-12-31")

    strategies = reporting.benchmark_strategies(
        cfg, class_bucket, returns, is_end
    )
    assert set(strategies) == {
        "permanent", "sixty_forty", "max_sharpe_static", "gmv",
        "risk_parity", "hrp",
    }
    as_of = returns.index[-1]
    window = returns.loc[:as_of]
    for name, fn in strategies.items():
        w = fn(as_of, window)
        assert w.sum() == pytest.approx(1.0, abs=1e-6), name
        assert (w >= -1e-9).all(), name


# --------------------------------------------------------------------- #
# current_strategy_with_logs
# --------------------------------------------------------------------- #
def test_current_strategy_with_logs_records_one_entry_per_rebalance():
    cfg = _small_cfg()
    returns = _synthetic_returns()
    class_bucket = pd.Series(BUCKETS)
    posture_cfg = data.load_config(
        data.PROJECT_ROOT / "config" / "regime_posture.yaml"
    )
    rf_series = pd.Series(0.03, index=returns.index)

    strategy_fn, bl_log, anomaly_log = reporting.current_strategy_with_logs(
        cfg, posture_cfg, class_bucket, rf_series, pd.Index([])
    )
    result = backtest.run(strategy_fn, returns, cfg)

    rebalance_dates = sorted(backtest.week_end_dates(returns.index))
    # Every rebalance that actually happened produced exactly one log
    # entry (keyed by date, not overwritten across calls).
    assert set(bl_log.keys()).issubset(set(rebalance_dates))
    assert len(bl_log) > 1
    assert anomaly_log == {}  # anomaly override off in _small_cfg
    assert len(result.weights) > 0


# --------------------------------------------------------------------- #
# build_summary
# --------------------------------------------------------------------- #
def _fake_result(daily_returns, weekly_turnover=0.01):
    equity = (1.0 + daily_returns).cumprod()
    turnover = pd.Series(
        weekly_turnover,
        index=sorted(backtest.week_end_dates(daily_returns.index)),
    )
    costs = pd.Series(0.0001, index=daily_returns.index)
    return backtest.BacktestResult(
        equity_curve=equity, daily_returns=daily_returns,
        weights=pd.DataFrame(index=daily_returns.index),
        turnover=turnover, costs=costs, metrics={},
    )


def test_build_summary_assembles_windows_and_paired_test():
    dates = pd.bdate_range("2020-01-01", periods=500)
    rng = np.random.default_rng(9)
    atlas_daily = pd.Series(rng.normal(0.0004, 0.01, len(dates)), index=dates)
    perm_daily = pd.Series(rng.normal(0.0003, 0.008, len(dates)), index=dates)
    rf = pd.Series(0.0, index=dates)

    results = {
        "atlas": _fake_result(atlas_daily),
        "permanent": _fake_result(perm_daily),
    }
    windows = {
        "window_a": (dates[0].isoformat(), dates[249].isoformat()),
        "window_b": (dates[250].isoformat(), dates[-1].isoformat()),
    }
    summary = reporting.build_summary(
        results, rf, windows, n_trials=171, sharpe_std_across_trials=0.1,
        provenance={"config_hash": "abc123"},
    )
    assert set(summary["windows"]) == {"window_a", "window_b"}
    for window_name in windows:
        w = summary["windows"][window_name]
        assert "atlas" in w and "permanent" in w
        assert "paired_atlas_vs_permanent" in w
        assert "deflated_sharpe_ratio_weekly" in w["atlas"]
        assert "deflated_sharpe_ratio_weekly" not in w["permanent"]
    assert summary["n_trials"] == 171
    assert summary["config_hash"] == "abc123"


# --------------------------------------------------------------------- #
# live_summary
# --------------------------------------------------------------------- #
def test_live_summary_reads_history_csv(tmp_path):
    path = tmp_path / "history.csv"
    path.write_text(
        "as_of,status,run_utc,one_way_wanted,one_way_executed,cap_binding,"
        "book_return,book_return_net,permanent_return,messages\n"
        "2026-10-23,ok,2026-10-26T19:38:19+00:00,0.5,0.5,False,,,,funding\n"
        "2026-10-30,ok,2026-10-31T07:37:38+00:00,0.01,0.01,False,"
        "-0.01,-0.0105,-0.009,\n"
        "2026-11-06,held,2026-11-07T07:00:00+00:00,,,,,,,stale data\n"
    )
    out = reporting.live_summary(path)
    assert out["n_weeks"] == 3
    assert out["n_weeks_decided"] == 2
    assert out["cumulative_book_return_net"] == pytest.approx(-0.0105)
    assert out["cumulative_permanent_return"] == pytest.approx(-0.009)
    assert len(out["weekly"]) == 2


# --------------------------------------------------------------------- #
# ablation_table (structural smoke test, small/fast config)
# --------------------------------------------------------------------- #
def test_ablation_table_shape_and_structural_no_ops():
    cfg = _small_cfg()
    returns = _synthetic_returns(n=300)
    class_bucket = pd.Series(BUCKETS)
    posture_cfg = data.load_config(
        data.PROJECT_ROOT / "config" / "regime_posture.yaml"
    )
    rf_series = pd.Series(0.03, index=returns.index)
    snapshot = reporting.DataSnapshot(
        prices=(1.0 + returns).cumprod() * 100,
        returns=returns, rf_series=rf_series, class_bucket=class_bucket,
        tickers=list(class_bucket.index), snapshot_date=returns.index[-1],
        price_cache_file="n/a", macro_cache_file="n/a",
    )
    windows = {
        "all": (returns.index[0].isoformat(), returns.index[-1].isoformat())
    }

    df = reporting.ablation_table(
        cfg, snapshot, posture_cfg, pd.Index([]), windows
    )
    assert set(df["module"]) == set(reporting.ABLATION_MODULES)
    assert set(df["window"]) == {"all"}
    # technical_view/momentum_view/anomaly_override are already off in
    # _small_cfg -- toggling them off again must be a true no-op.
    no_ops = df[df["module"].isin(
        ["technical_view", "momentum_view", "anomaly_override"]
    )]
    assert (no_ops["structural_no_op"]).all()
    assert (no_ops["delta_excess_sharpe"] == 0.0).all()


def test_weekly_curves_start_at_one_and_compound():
    days = pd.bdate_range("2020-01-01", periods=12)
    result = SimpleNamespace(daily_returns=pd.Series(0.01, index=days))
    curves = reporting.weekly_curves_df({"a": result}, str(days[2].date()))
    assert curves["a"].iloc[0] == 1.0
    assert curves.index[0] == days[1]
    assert curves["a"].iloc[-1] == pytest.approx(1.01 ** 10)
