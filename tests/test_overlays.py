import numpy as np
import pandas as pd
import pytest

from atlas import overlays, strategy

CLASS_BUCKET = pd.Series(
    {"UP": "equity", "DOWN": "commodity", "BOND": "fixed_income",
     "CASH": "cash"}
)


def _returns(n=300):
    idx = pd.bdate_range("2015-01-01", periods=n)
    wiggle = np.where(np.arange(n) % 2 == 0, 0.01, -0.01)
    return pd.DataFrame(
        {"UP": 0.002 + wiggle, "DOWN": -0.002 + wiggle,
         "BOND": 0.0005, "CASH": 0.0001},
        index=idx,
    )


def _equal():
    return pd.Series(0.25, index=CLASS_BUCKET.index)


def test_trend_filter_moves_only_downtrending_assets_to_cash():
    w = overlays.trend_filter(_equal(), _returns(), "CASH", 210)
    assert w.to_dict() == pytest.approx(
        {"UP": 0.25, "DOWN": 0.0, "BOND": 0.25, "CASH": 0.5}
    )


def test_trend_filter_needs_full_history():
    w = overlays.trend_filter(_equal(), _returns(100), "CASH", 210)
    pd.testing.assert_series_equal(w, _equal())


def test_vol_target_hits_target_and_keeps_risky_mix():
    weights = pd.Series({"UP": 0.6, "DOWN": 0.3, "BOND": 0.1, "CASH": 0.0})
    w = overlays.vol_target(weights, _returns(), "CASH", 0.05, 63)
    assert w.sum() == pytest.approx(1.0)
    assert (w >= 0).all()
    assert w["UP"] / w["DOWN"] == pytest.approx(2.0)
    vol = (_returns().tail(63) @ w).std(ddof=1) * np.sqrt(252)
    assert vol == pytest.approx(0.05, rel=1e-2)


def test_vol_target_never_levers_up():
    w = overlays.vol_target(_equal(), _returns(), "CASH", 5.0, 63)
    pd.testing.assert_series_equal(w, _equal())


def test_overlays_off_returns_the_same_strategy():
    def fn(as_of, window):
        return _equal()

    assert overlays.with_risk_overlays(fn, {}, CLASS_BUCKET) is fn


def test_overlays_use_no_data_after_the_decision_date():
    cfg = {"overlays": {
        "trend_filter": {"enabled": True, "lookback_days": 210},
        "vol_target": {
            "enabled": True, "target_vol": 0.05, "lookback_days": 63
        },
    }}
    fn = overlays.with_risk_overlays(
        lambda as_of, window: _equal(), cfg, CLASS_BUCKET
    )
    full = _returns()
    shocked = full.copy()
    shocked.iloc[260:] = -0.05
    as_of = full.index[259]
    pd.testing.assert_series_equal(
        fn(as_of, full.loc[:as_of]), fn(as_of, shocked.loc[:as_of])
    )


def test_market_proxy_and_cash_exclusion_follow_config():
    cfg = {"black_litterman": {}}
    assert strategy.market_proxy_weights(CLASS_BUCKET, cfg)["CASH"] == 0.25
    assert strategy.max_sharpe_exclusions(CLASS_BUCKET, cfg) is None
    cfg = {
        "black_litterman": {"market_proxy": "sixty_forty"},
        "overlays": {"vol_target": {"enabled": True}},
    }
    proxy = strategy.market_proxy_weights(CLASS_BUCKET, cfg)
    assert proxy["UP"] == pytest.approx(0.6)
    assert proxy["CASH"] == 0.0
    assert strategy.max_sharpe_exclusions(CLASS_BUCKET, cfg) == ["CASH"]
    with pytest.raises(ValueError):
        strategy.market_proxy_weights(
            CLASS_BUCKET, {"black_litterman": {"market_proxy": "x"}}
        )


def test_trend_filter_reports_what_it_sold():
    seen = {}
    cfg = {"overlays": {"trend_filter": {"enabled": True,
                                         "lookback_days": 210}}}
    fn = overlays.with_risk_overlays(
        lambda as_of, window: _equal(), cfg, CLASS_BUCKET, seen.update
    )
    r = _returns()
    w = fn(r.index[-1], r)
    assert seen["trend_filter"]["sold"] == pytest.approx({"DOWN": 0.25})
    assert seen["trend_filter"]["moved_to_cash"] == pytest.approx(0.25)
    assert w["CASH"] == pytest.approx(0.5)
