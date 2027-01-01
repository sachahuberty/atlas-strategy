"""Tests for the sleeve mix (src/atlas/sleeves.py, sleeve_models.py)."""

import copy

import numpy as np
import pandas as pd
import pytest

from atlas import backtest, data, sleeve_models, sleeves

TICKERS = [
    "AGG", "BIL", "DBC", "EFA", "GLD", "HYG", "IEF", "IWM", "LQD", "QQQ",
    "SPY", "TIP", "TLT", "VNQ", "VWO",
]
EQUITY = {"SPY", "QQQ", "IWM", "EFA", "VWO"}


@pytest.fixture(scope="module")
def cfg():
    cfg = copy.deepcopy(data.load_config())
    mix = cfg["sleeve_mix"]
    # one cheap setting per model keeps the suite fast
    mix["normality"].update(first_year=2012, hidden_layers=[[2]], seeds=[0], max_iter=30)
    mix["forecast"].update(first_year=2013, horizon_days=[10], models=["ridge"], scale_until="2013-06-30")
    return cfg


@pytest.fixture(scope="module")
def returns():
    rng = np.random.default_rng(3)
    dates = pd.bdate_range("2010-01-04", "2013-12-31")
    market = rng.normal(0.0004, 0.01, len(dates))
    out = {}
    for t in TICKERS:
        if t == "BIL":
            out[t] = np.full(len(dates), 0.00002)
        else:
            beta = 1.0 if t in EQUITY else -0.1
            out[t] = beta * market + rng.normal(0.0001, 0.005, len(dates))
    return pd.DataFrame(out, index=dates)


@pytest.fixture(scope="module")
def rf(returns):
    return pd.Series(0.00002, index=returns.index)


@pytest.fixture(scope="module")
def buckets():
    return pd.Series({t: "equity" if t in EQUITY else "other" for t in TICKERS})


@pytest.fixture(scope="module")
def dates(returns):
    weekly = pd.DatetimeIndex(sorted(backtest.week_end_dates(returns.index)))
    return weekly[weekly >= "2011-01-01"]  # 2011-2012 train the models


@pytest.fixture(scope="module")
def built(returns, rf, buckets, dates, cfg):
    normal = sleeve_models.normality(returns, dates, cfg)
    forecast = sleeve_models.forecasts(returns, rf, dates, buckets, cfg)
    return sleeves.sleeve_weights(returns, dates, cfg, normal, forecast)


def test_every_sleeve_is_long_only_and_fully_allocated(built, cfg):
    for name, w in {**built, "mix": sleeves.mix(built, cfg)}.items():
        assert w.min().min() >= 0.0, name
        np.testing.assert_allclose(w.sum(axis=1), 1.0, atol=1e-9)


def test_weights_never_depend_on_later_data(built, returns, rf, buckets, dates, cfg):
    """Corrupt everything after a cut-off: earlier decisions must not move."""
    cut = pd.Timestamp("2013-06-28")
    changed = returns.copy()
    after = changed.index > cut
    changed.loc[after] = -3.0 * changed.loc[after] + 0.01
    normal = sleeve_models.normality(changed, dates, cfg)
    forecast = sleeve_models.forecasts(changed, rf, dates, buckets, cfg)
    redo = sleeves.sleeve_weights(changed, dates, cfg, normal, forecast)
    for name in built:
        pd.testing.assert_frame_equal(built[name].loc[:cut], redo[name].loc[:cut], obj=name)
        assert not np.allclose(built[name].loc[dates[-1]], redo[name].loc[dates[-1]]), name


def test_shifting_prices_one_day_changes_decisions(built, returns, rf, buckets, dates, cfg):
    shifted = returns.shift(1).fillna(0.0)
    normal = sleeve_models.normality(shifted, dates, cfg)
    forecast = sleeve_models.forecasts(shifted, rf, dates, buckets, cfg)
    redo = sleeves.mix(sleeves.sleeve_weights(shifted, dates, cfg, normal, forecast), cfg)
    assert not np.allclose(sleeves.mix(built, cfg), redo)


def test_forecast_target_is_known_only_after_the_horizon(returns, rf, buckets, dates, cfg):
    _, _, known = sleeve_models.forecast_panel(returns, rf, dates, buckets, 10, cfg)
    day = known.index.get_level_values(0)
    position = pd.Series(range(len(returns)), returns.index)
    ok = known.notna().to_numpy()
    gap = position[known[ok]].to_numpy() - position[day[ok]].to_numpy()
    assert (gap == 10).all()


def test_equal_risk_weights_equalise_risk_contributions():
    vol = np.array([0.01, 0.02, 0.005])
    corr = np.array([[1.0, 0.5, -0.2], [0.5, 1.0, 0.1], [-0.2, 0.1, 1.0]])
    cov = np.outer(vol, vol) * corr
    w = sleeves.equal_risk_weights(cov)
    share = w * (cov @ w) / (w @ cov @ w)
    np.testing.assert_allclose(share, 1 / 3, atol=1e-6)


def test_banded_trend_keeps_its_state_inside_the_band():
    prices = pd.DataFrame({"A": [100.0] * 5 + [110, 104, 103, 90, 97]})
    state = sleeves.banded_trend(prices, window=5, band=0.05)["A"]
    assert state.iloc[5] == 1.0          # clearly above
    assert state.iloc[7] == 1.0          # back near the average: unchanged
    assert state.iloc[8] == 0.0          # clearly below
    assert state.iloc[9] == 0.0          # near the average again: unchanged


def test_variance_clock_look_back_shortens_when_volatility_rises():
    n = 900
    calm = np.tile([0.001, -0.001], n // 2)
    wild = calm.copy()
    wild[-60:] *= 10
    r = pd.DataFrame({"calm": calm, "wild": wild})
    trend = pd.DataFrame({c: np.linspace(100, 200, n) for c in r})
    clock = {"days": 200, "min_days": 20, "max_days": 400}
    avg = sleeves.variance_clock_average(r, trend, clock).iloc[-1]
    # on a rising line, a shorter look-back gives a higher average
    assert avg["calm"] == pytest.approx(trend["calm"].iloc[-200:].mean(), rel=1e-3)
    assert avg["wild"] > avg["calm"] + 5


def test_equity_sleeve_holds_no_equity_in_a_downtrend(returns, dates, cfg):
    falling = returns.copy()
    falling[["SPY", "QQQ"]] = -0.002
    inp = sleeves.SleeveInputs(falling, dates, cfg)
    w = sleeves.equity_sleeve(inp, pd.Series(1.0, dates))
    assert w[["SPY", "QQQ"]].abs().max().max() == 0.0


def test_mix_normalises_shares_and_skips_zero(cfg, dates):
    c = copy.deepcopy(cfg)
    c["sleeve_mix"]["shares"] = {"equity": 2.0, "risk": 2.0, "momentum": 0.0, "forecast": 0.0}
    a = pd.DataFrame({"SPY": 1.0, "BIL": 0.0}, index=dates)
    b = pd.DataFrame({"SPY": 0.0, "BIL": 1.0}, index=dates)
    np.testing.assert_allclose(sleeves.mix({"equity": a, "risk": b}, c), 0.5)


def test_as_strategy_runs_in_the_backtester(built, returns, dates, cfg):
    targets = sleeves.mix(built, cfg)
    c = copy.deepcopy(cfg)
    c["rebalance"]["max_weekly_turnover"] = c["sleeve_mix"]["max_weekly_turnover"]
    result = backtest.run(sleeves.as_strategy(targets), returns.loc[dates[0]:], c)
    assert np.isfinite(result.daily_returns).all()


def test_sleeve_mix_is_off_by_default():
    assert data.load_config()["sleeve_mix"]["enabled"] is False
