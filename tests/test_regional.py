"""Atlas on other markets: data building and the run itself."""
import numpy as np
import pandas as pd
import pytest

from atlas import data, regional

DAYS = pd.bdate_range("2012-01-02", periods=900)


def test_bond_return_earns_the_yield_when_yields_do_not_move():
    y = pd.Series(0.03, index=DAYS)
    r = regional.par_bond_returns(y, 10)
    years = (DAYS[-1] - DAYS[0]).days / 365.25
    assert (1 + r).prod() ** (1 / years) - 1 == pytest.approx(
        (1 + 0.015) ** 2 - 1, abs=1e-4
    )


def test_bond_falls_by_its_duration_when_yields_rise():
    y = pd.Series([0.02, 0.03], index=DAYS[:2])
    assert regional.par_bond_returns(y, 10).iloc[1] == pytest.approx(
        -0.0858, abs=3e-4      # a 2% par bond priced at 3%
    )
    fee = regional.par_bond_returns(y, 10, 0.01).iloc[1]
    assert fee < regional.par_bond_returns(y, 10).iloc[1]


def test_cash_uses_yesterdays_rate_and_counts_weekends():
    days = pd.DatetimeIndex(["2020-01-02", "2020-01-03", "2020-01-06"])
    rate = pd.Series([0.0365, 0.073, 0.99], index=days)
    r = regional.cash_returns(rate, days)
    assert r.tolist() == pytest.approx([0.0, 0.0001, 0.0006])


def test_price_fixes_remove_a_spike_and_apply_a_split():
    p = pd.DataFrame({"A": [100.0, 10.0, 95.0, 11.0]}, index=DAYS[:4])
    fixed = regional.fix_prices(p, {"A": {
        "drop": [str(DAYS[2].date())],
        "rescale": {str(DAYS[1].date()): 0.1},
    }, "NOT_HELD": {"drop": ["2020-01-01"]}})
    assert fixed["A"].ffill().tolist() == [10.0, 10.0, 10.0, 11.0]


@pytest.mark.parametrize(
    "key", list(regional.load_regional_config()["markets"])
)
def test_every_market_can_run_the_strategy(key):
    rcfg = regional.load_regional_config()
    m = rcfg["markets"][key]
    classes = pd.Series(m["universe"])
    assert classes[m["index_ticker"]] == "equity"
    assert (classes == "cash").sum() == 1
    assert {"equity", "fixed_income", "commodity"} <= set(classes)
    assert m["windows"]["full"] == [m["report_start"], rcfg["end_date"]]
    cfg = regional.market_config(data.load_config(), m)
    cfg["regimes"]["market_ticker"] = "ACWI"
    assert cfg == data.load_config()     # nothing else was changed


@pytest.fixture(scope="module")
def small_market():
    rng = np.random.default_rng(0)
    market = {
        "index_ticker": "IDX", "report_start": str(DAYS[800].date()),
        "risk_free": {"fred_series": "X"},
        "universe": {"IDX": "equity", "EQ2": "equity", "JGB5": "fixed_income",
                     "JGB10": "fixed_income", "AU": "commodity",
                     "AG": "commodity", "CASH": "cash"},
    }
    steps = rng.normal(3e-4, 0.01, (900, 4))
    prices = pd.DataFrame(
        100 * np.exp(steps.cumsum(0)), DAYS, ["IDX", "EQ2", "AU", "AG"]
    )
    prices.loc[DAYS[:20], "AU"] = np.nan          # listed later
    yields = pd.DataFrame(
        {5: 0.02, 10: 0.03}, index=DAYS
    ) + rng.normal(0, 2e-4, (900, 1)).cumsum(0)
    rcfg = {"end_date": str(DAYS[-5].date()), "jgb": {"annual_fee": 0.001}}
    rate = pd.Series(0.01, index=DAYS[:1])
    return market, regional.build_snapshot(market, prices, rate, yields, rcfg)


def test_snapshot_starts_when_every_fund_exists(small_market):
    market, snap = small_market
    assert snap.prices.index[0] == DAYS[20]
    assert snap.prices.index[-1] == DAYS[-5]
    assert list(snap.prices.columns) == list(market["universe"])
    assert not snap.prices.isna().any().any()


def test_run_market_matches_the_index_and_ignores_the_future(small_market):
    market, snap = small_market
    cfg = data.load_config()
    cfg["modules"]["anomaly_override"] = False      # no TensorFlow here
    posture = data.load_config(
        data.PROJECT_ROOT / "config" / "regime_posture.yaml"
    )
    results, info = regional.run_market(cfg, posture, market, snap)
    start = market["report_start"]
    pd.testing.assert_series_equal(
        results["index"].daily_returns[start:],
        snap.returns["IDX"][start:], check_names=False,
    )
    w = results["atlas"].weights[start:]
    assert (w >= -1e-9).all().all()
    assert np.allclose(w.sum(axis=1), 1.0)
    assert info["weeks"] > 100

    cut = snap.returns.index[-40]
    later = snap.returns.copy()
    later.loc[later.index > cut, "IDX"] += 0.05
    changed = regional.run_market(
        cfg, posture, market, type(snap)(**{**snap.__dict__,
                                            "returns": later}),
    )[0]
    pd.testing.assert_frame_equal(
        changed["atlas"].weights.loc[:cut], results["atlas"].weights.loc[:cut]
    )


def test_stats_use_calendar_years():
    r = pd.Series(0.0, index=pd.bdate_range("2020-01-01", "2022-01-01"))
    r.iloc[10] = 0.21
    stats = regional.window_stats(r, r * 0.0, "2020-01-01", "2022-01-01")
    assert stats["return"] == pytest.approx(0.10, abs=1e-3)
    assert stats["growth_of_100"] == pytest.approx(121.0)


def test_run_starts_on_a_full_week():
    days = pd.DatetimeIndex(
        ["2013-07-18", "2013-07-19",                       # Thu, Fri
         "2013-07-22", "2013-07-23", "2013-07-24"]         # short week
    ).append(pd.bdate_range("2013-07-29", periods=5))
    assert regional.first_full_week(days, 0) == 5
    assert regional.first_full_week(days, 5) == 5
