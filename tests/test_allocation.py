"""Constraint tests for allocation.py (stages 2-3, 8)."""

import numpy as np
import pandas as pd
import pytest

from atlas.allocation import (
    apply_defensive_tilt,
    black_litterman,
    covariance_matrix,
    equilibrium_returns,
    gmv,
    hrp,
    implied_risk_aversion,
    max_sharpe,
    mean_returns,
    permanent,
    risk_contribution_shares,
    risk_parity,
    sixty_forty,
    tracking_error_min,
    utility_select,
)

CFG = {"constraints": {"per_asset_cap": 0.6}}


@pytest.fixture
def synthetic_returns():
    rng = np.random.default_rng(42)
    tickers = ["A", "B", "C", "D"]
    data = rng.normal(0.0004, 0.01, size=(500, 4))
    return pd.DataFrame(data, columns=tickers)


def _assert_valid_weights(w: pd.Series, cap: float = 0.6):
    assert w.sum() == pytest.approx(1.0, abs=1e-6)
    assert (w >= -1e-9).all()
    assert (w <= cap + 1e-6).all()


# --- ANALYSIS_V4 Sec 2.4/6 Tier 1 action 7: covariance method --------
@pytest.fixture
def mixed_vol_returns():
    # One near-zero-vol "cash-like" asset (BIL) alongside several much
    # higher-vol ones (a ~190x vol ratio, like the real universe's BIL
    # vs. SLV/USO), independent draws so the only structure is the vol
    # spread itself.
    rng = np.random.default_rng(7)
    n = 756
    ann_vols = {
        "BIL": 0.0023, "AGG": 0.04, "ACWI": 0.15, "SLV": 0.42, "USO": 0.36,
    }
    data = {
        t: rng.normal(0.0002, v / np.sqrt(252), n) for t, v in ann_vols.items()
    }
    return pd.DataFrame(data)


def test_ledoit_wolf_inflates_low_vol_asset(mixed_vol_returns):
    # Documents the bug being fixed: plain Ledoit-Wolf's shrinkage
    # target (average variance x identity) pulls BIL's tiny variance
    # toward the universe's much larger average, inflating it well
    # beyond any reasonable estimation-noise margin.
    cov = covariance_matrix(mixed_vol_returns, method="ledoit_wolf")
    bil_vol = np.sqrt(cov.loc["BIL", "BIL"])
    sample_vol = mixed_vol_returns["BIL"].std(ddof=1) * np.sqrt(252)
    assert bil_vol > sample_vol * 2  # measured ~12.8x on the real universe


def test_ledoit_wolf_corr_preserves_low_vol_asset(mixed_vol_returns):
    cov = covariance_matrix(mixed_vol_returns, method="ledoit_wolf_corr")
    bil_vol = np.sqrt(cov.loc["BIL", "BIL"])
    sample_vol = mixed_vol_returns["BIL"].std(ddof=1) * np.sqrt(252)
    assert abs(bil_vol - sample_vol) / sample_vol < 0.10


def test_ledoit_wolf_corr_matches_ledoit_wolf_shrinkage_direction(
    mixed_vol_returns,
):
    # The high-vol assets' own variances should be largely unaffected
    # either way (they're already close to the shrinkage target there);
    # only the low-vol asset's treatment should differ materially.
    cov_corr = covariance_matrix(mixed_vol_returns, method="ledoit_wolf_corr")
    cov_sample = covariance_matrix(mixed_vol_returns, method="sample")
    for ticker in ("ACWI", "SLV", "USO"):
        vol_corr = np.sqrt(cov_corr.loc[ticker, ticker])
        vol_sample = np.sqrt(cov_sample.loc[ticker, ticker])
        assert abs(vol_corr - vol_sample) / vol_sample < 0.10


def test_covariance_matrix_unknown_method_raises(synthetic_returns):
    with pytest.raises(ValueError, match="not_a_real_method"):
        covariance_matrix(synthetic_returns, method="not_a_real_method")


def test_max_sharpe_respects_constraints(synthetic_returns):
    mu = mean_returns(synthetic_returns)
    cov = covariance_matrix(synthetic_returns)
    _assert_valid_weights(max_sharpe(mu, cov, CFG))


def test_max_sharpe_cash_degeneracy_without_exclude():
    # A near-zero-vol, near-zero-return "cash" asset gets a large
    # weight purely from the rf=0 Sharpe objective's degeneracy, not
    # because of any real expected-return edge (stage 11 finding).
    mu = pd.Series({"A": 0.05, "B": 0.08, "CASH": 0.0001})
    cov = pd.DataFrame(
        [[0.04, 0.01, 0.0], [0.01, 0.09, 0.0], [0.0, 0.0, 1e-5]],
        index=["A", "B", "CASH"],
        columns=["A", "B", "CASH"],
    )
    w = max_sharpe(mu, cov, CFG)
    assert w["CASH"] > 0.2


def test_max_sharpe_exclude_removes_cash_and_renormalizes():
    mu = pd.Series({"A": 0.05, "B": 0.08, "CASH": 0.0001})
    cov = pd.DataFrame(
        [[0.04, 0.01, 0.0], [0.01, 0.09, 0.0], [0.0, 0.0, 1e-5]],
        index=["A", "B", "CASH"],
        columns=["A", "B", "CASH"],
    )
    w = max_sharpe(mu, cov, CFG, exclude=["CASH"])
    assert w["CASH"] == 0.0
    _assert_valid_weights(w)


def test_max_sharpe_exclude_none_matches_default_behavior(synthetic_returns):
    mu = mean_returns(synthetic_returns)
    cov = covariance_matrix(synthetic_returns)
    w_default = max_sharpe(mu, cov, CFG)
    w_explicit_none = max_sharpe(mu, cov, CFG, exclude=None)
    pd.testing.assert_series_equal(w_default, w_explicit_none)


def test_gmv_respects_constraints(synthetic_returns):
    cov = covariance_matrix(synthetic_returns)
    _assert_valid_weights(gmv(cov, CFG))


def test_gmv_variance_beats_equal_weight(synthetic_returns):
    cov = covariance_matrix(synthetic_returns)
    n = len(cov)
    equal_weight = pd.Series(1.0 / n, index=cov.index)
    equal_var = equal_weight @ cov.values @ equal_weight

    w = gmv(cov, CFG)
    gmv_var = w.to_numpy() @ cov.to_numpy() @ w.to_numpy()

    assert gmv_var <= equal_var + 1e-9


def test_risk_parity_respects_constraints(synthetic_returns):
    cov = covariance_matrix(synthetic_returns)
    _assert_valid_weights(risk_parity(cov, CFG))


def test_risk_parity_contributions_are_approximately_equal(synthetic_returns):
    cov = covariance_matrix(synthetic_returns)
    w = risk_parity(cov, CFG)
    risk_contrib = w.to_numpy() * (cov.to_numpy() @ w.to_numpy())
    assert risk_contrib.std() < 1e-3


# --- solver convergence on a realistic multi-asset covariance --------
# The 4-asset iid fixture above has equal weight as its true answer, so
# it cannot tell a converged optimizer from one that never moved.
# Vols here span T-bills (0.3%) to silver (32%), like the real universe.
def _diagonal_cov(vols):
    tickers = [f"A{i}" for i in range(len(vols))]
    return pd.DataFrame(
        np.diag(np.square(vols)), index=tickers, columns=tickers
    )


def _multi_asset_cov():
    vols = np.array(
        [0.003, 0.015, 0.02, 0.05, 0.06, 0.07, 0.08, 0.14, 0.15, 0.16,
         0.17, 0.18, 0.20, 0.22, 0.32]
    )
    n = len(vols)
    corr = np.full((n, n), 0.2)
    corr[7:, 7:] = 0.6
    np.fill_diagonal(corr, 1.0)
    tickers = [f"A{i}" for i in range(n)]
    return pd.DataFrame(
        np.outer(vols, vols) * corr, index=tickers, columns=tickers
    )


def test_risk_parity_known_answer_is_inverse_vol_when_uncorrelated():
    vols = np.array([0.01, 0.05, 0.10, 0.20])
    w = risk_parity(
        _diagonal_cov(vols), {"constraints": {"per_asset_cap": 1.0}}
    )
    expected = (1.0 / vols) / (1.0 / vols).sum()
    assert w.to_numpy() == pytest.approx(expected, abs=1e-5)


def test_risk_parity_equalizes_risk_shares_on_multi_asset_covariance():
    cov = _multi_asset_cov()
    w = risk_parity(cov, {"constraints": {"per_asset_cap": 1.0}})
    shares = risk_contribution_shares(w, cov)
    assert shares.to_numpy() == pytest.approx(
        [1.0 / len(cov)] * len(cov), abs=1e-4
    )


def test_risk_parity_is_not_equal_weight_when_vols_differ():
    cov = _multi_asset_cov()
    cfg = {"constraints": {"per_asset_cap": 0.2}}
    w = risk_parity(cov, cfg)
    _assert_valid_weights(w, cap=0.2)
    # Riskiest asset gets far less than 1/n, and no asset dominates risk.
    assert w.iloc[-1] < 0.5 / len(cov)
    equal = pd.Series(1.0 / len(cov), index=cov.index)
    assert (
        risk_contribution_shares(w, cov).max()
        < risk_contribution_shares(equal, cov).max()
    )


@pytest.mark.parametrize("cap", [0.5, 0.2])
def test_gmv_satisfies_optimality_conditions(cap):
    cov = _multi_asset_cov()
    w = gmv(cov, {"constraints": {"per_asset_cap": cap}})
    _assert_valid_weights(w, cap=cap)
    # KKT: marginal variance is equal across interior assets, no lower
    # for assets held at zero, no higher for assets held at the cap.
    marginal = pd.Series(cov.to_numpy() @ w.to_numpy(), index=cov.index)
    interior = (w > 1e-5) & (w < cap - 1e-5)
    level = marginal[interior].mean()
    tol = 1e-3 * marginal.max()
    assert (marginal[interior] - level).abs().max() < tol
    assert (marginal[w <= 1e-5] >= level - tol).all()
    assert (marginal[w >= cap - 1e-5] <= level + tol).all()


def test_optimizers_are_invariant_to_covariance_units():
    # Daily vs annualized covariance must not change the answer: this
    # is the property the unscaled objectives violated.
    cov = _multi_asset_cov()
    cfg = {"constraints": {"per_asset_cap": 0.2}}
    for fn in (gmv, risk_parity):
        assert fn(cov, cfg).to_numpy() == pytest.approx(
            fn(cov / 252.0, cfg).to_numpy(), abs=1e-4
        )


def test_hrp_respects_constraints(synthetic_returns):
    _assert_valid_weights(hrp(synthetic_returns, CFG))


def test_hrp_equal_weight_for_iid_equal_variance_assets():
    # Uncorrelated assets with identical variance: HRP should reduce
    # to (approximately) equal weight, since no cluster dominates.
    rng = np.random.default_rng(42)
    tickers = ["A", "B", "C", "D"]
    data = rng.normal(0.0, 0.01, size=(1000, 4))
    returns = pd.DataFrame(data, columns=tickers)
    w = hrp(returns, CFG)
    assert w.to_numpy() == pytest.approx([0.25] * 4, abs=0.05)


def test_hrp_caps_a_dominant_low_variance_asset():
    # One near-riskless asset (tiny variance) should get capped, not
    # allowed to swallow the whole portfolio (the BIL/T-bill failure
    # mode vanilla HRP is prone to).
    rng = np.random.default_rng(5)
    tickers = ["RISKY_A", "RISKY_B", "RISKY_C", "CASH_LIKE"]
    data = np.column_stack([
        rng.normal(0.0, 0.015, 500),
        rng.normal(0.0, 0.016, 500),
        rng.normal(0.0, 0.017, 500),
        rng.normal(0.0, 0.0002, 500),
    ])
    returns = pd.DataFrame(data, columns=tickers)
    w = hrp(returns, CFG)
    _assert_valid_weights(w)
    assert w["CASH_LIKE"] <= CFG["constraints"]["per_asset_cap"] + 1e-6


def test_tracking_error_min_recovers_feasible_benchmark(synthetic_returns):
    cov = covariance_matrix(synthetic_returns)
    benchmark = pd.Series(0.25, index=cov.index)
    w = tracking_error_min(cov, benchmark, CFG)
    pd.testing.assert_series_equal(w, benchmark, check_exact=False, atol=1e-4)


def test_permanent_splits_25_each():
    class_bucket = pd.Series(
        {
            "SPY": "equity",
            "AGG": "fixed_income",
            "GLD": "commodity",
            "BIL": "cash",
        }
    )
    w = permanent(class_bucket)
    assert w.sum() == pytest.approx(1.0)
    assert w.to_numpy() == pytest.approx([0.25, 0.25, 0.25, 0.25])


def test_permanent_splits_equally_within_bucket():
    class_bucket = pd.Series(
        {"SPY": "equity", "QQQ": "equity", "AGG": "fixed_income",
         "GLD": "commodity", "BIL": "cash"}
    )
    w = permanent(class_bucket)
    assert w["SPY"] == pytest.approx(0.125)
    assert w["QQQ"] == pytest.approx(0.125)
    assert w["AGG"] == pytest.approx(0.25)


def test_sixty_forty_split():
    class_bucket = pd.Series({"SPY": "equity", "AGG": "fixed_income"})
    w = sixty_forty(class_bucket)
    assert w["SPY"] == pytest.approx(0.6)
    assert w["AGG"] == pytest.approx(0.4)


def test_permanent_uncapped_by_default():
    # Stage 11 Tier 3: cap defaults to None, so a lone `cash` member at
    # 25% (well above a 20% cap) is untouched unless a caller opts in.
    class_bucket = pd.Series(
        {"SPY": "equity", "AGG": "fixed_income", "GLD": "commodity", "BIL": "cash"}
    )
    w = permanent(class_bucket)
    assert w["BIL"] == pytest.approx(0.25)


def test_permanent_caps_a_dominant_single_member_bucket():
    # cash/commodity are single-member buckets (25% each, over a 20%
    # cap); equity/fixed_income have enough members with enough
    # collective room to absorb the excess (DIAGNOSTIC.md Sec 5.2 item
    # 1's real scenario: BIL alone in `cash` breaches the per-asset
    # cap that every optimizer already respects). Too few total assets
    # relative to `cap` makes capping mathematically infeasible (e.g.
    # 4 equal 25% buckets can't all be capped at 20% and still sum to
    # 1) -- this fixture has enough assets (7 * 0.20 = 1.4 >= 1) to
    # avoid that degenerate case.
    class_bucket = pd.Series(
        {"SPY": "equity", "QQQ": "equity", "VTI": "equity",
         "AGG": "fixed_income", "IEF": "fixed_income",
         "GLD": "commodity", "BIL": "cash"}
    )
    w = permanent(class_bucket, cap=0.20)
    _assert_valid_weights(w, cap=0.20)
    assert w["BIL"] == pytest.approx(0.20)
    assert w["GLD"] == pytest.approx(0.20)


def test_permanent_cap_is_a_noop_when_nothing_exceeds_it():
    class_bucket = pd.Series(
        {"SPY": "equity", "QQQ": "equity", "AGG": "fixed_income",
         "GLD": "commodity", "BIL": "cash"}
    )
    uncapped = permanent(class_bucket)
    loosely_capped = permanent(class_bucket, cap=0.9)
    pd.testing.assert_series_equal(uncapped, loosely_capped)


def test_sixty_forty_caps_a_dominant_single_member_bucket():
    # A single equity ticker would take the full 60% -- well above a
    # 20% cap -- unless capped and redistributed. 4 fixed_income
    # members give enough room (5 assets * 0.20 cap = 1.0, exactly
    # feasible) for every asset to land at exactly the cap.
    class_bucket = pd.Series(
        {"SPY": "equity", "AGG": "fixed_income", "IEF": "fixed_income",
         "TLT": "fixed_income", "SHY": "fixed_income"}
    )
    w = sixty_forty(class_bucket, cap=0.20)
    _assert_valid_weights(w, cap=0.20)
    assert w["SPY"] == pytest.approx(0.20)
    assert w["AGG"] == pytest.approx(0.20)
    assert w.sum() == pytest.approx(1.0)


def test_utility_select_picks_higher_utility_candidate():
    mu = pd.Series({"A": 0.10, "B": 0.10})
    cov = pd.DataFrame(
        {"A": [0.04, 0.0], "B": [0.0, 0.01]}, index=["A", "B"]
    )
    candidates = {
        "risky": pd.Series({"A": 1.0, "B": 0.0}),
        "safe": pd.Series({"A": 0.0, "B": 1.0}),
    }
    # Same expected return, lower vol -> "safe" must win on utility.
    name, weights = utility_select(candidates, mu, cov, risk_aversion=5)
    assert name == "safe"
    pd.testing.assert_series_equal(weights, candidates["safe"])


def test_apply_defensive_tilt_shifts_weight_into_target_bucket():
    class_bucket = pd.Series(
        {"A": "equity", "B": "equity", "C": "fixed_income"}
    )
    weights = pd.Series({"A": 0.5, "B": 0.3, "C": 0.2})
    cfg = {"constraints": {"per_asset_cap": 1.0}}

    tilted = apply_defensive_tilt(
        weights, class_bucket, {"fixed_income": 0.10}, cfg
    )

    assert tilted.sum() == pytest.approx(1.0)
    assert tilted["C"] == pytest.approx(0.30, abs=1e-6)
    # Funded pro rata out of equity: the A:B ratio must be preserved.
    assert tilted["A"] / tilted["B"] == pytest.approx(0.5 / 0.3)


def test_apply_defensive_tilt_respects_cap():
    class_bucket = pd.Series({"A": "equity", "B": "fixed_income"})
    weights = pd.Series({"A": 0.85, "B": 0.15})
    cfg = {"constraints": {"per_asset_cap": 0.6}}

    tilted = apply_defensive_tilt(
        weights, class_bucket, {"fixed_income": 0.30}, cfg
    )

    assert tilted.sum() == pytest.approx(1.0)
    assert (tilted <= 0.6 + 1e-6).all()


# --- stage 8: Black-Litterman fusion ----------------------------------

BL_TICKERS = ["A", "B"]
BL_COV = pd.DataFrame(
    {"A": [0.04, 0.01], "B": [0.01, 0.09]}, index=BL_TICKERS
)


def test_implied_risk_aversion_matches_hand_computed_formula():
    from atlas.metrics import ann_return, ann_vol

    rng = np.random.default_rng(7)
    market_returns = pd.Series(rng.normal(0.0005, 0.008, 500))
    rf = 0.02

    delta = implied_risk_aversion(market_returns, rf=rf)

    expected = (ann_return(market_returns) - rf) / ann_vol(market_returns) ** 2
    assert delta == pytest.approx(expected)


def test_implied_risk_aversion_falls_back_on_near_zero_variance():
    constant_returns = pd.Series([0.0004] * 300)
    delta = implied_risk_aversion(constant_returns, rf=0.02, fallback=2.5)
    assert delta == 2.5


def test_implied_risk_aversion_decreases_with_higher_rf():
    rng = np.random.default_rng(11)
    market_returns = pd.Series(rng.normal(0.0005, 0.008, 500))

    low_rf_delta = implied_risk_aversion(market_returns, rf=0.0)
    high_rf_delta = implied_risk_aversion(market_returns, rf=0.05)

    assert high_rf_delta < low_rf_delta


def test_equilibrium_returns_known_formula():
    market_weights = pd.Series({"A": 0.5, "B": 0.5})
    delta = 2.5
    prior = equilibrium_returns(market_weights, BL_COV, delta)

    expected = delta * (BL_COV.to_numpy() @ market_weights.to_numpy())
    np.testing.assert_allclose(prior.reindex(BL_TICKERS).to_numpy(), expected)


def test_black_litterman_no_views_returns_prior_unchanged():
    prior = pd.Series({"A": 0.06, "B": 0.12})
    posterior = black_litterman(prior, BL_COV, None, None, None, tau=0.05)
    pd.testing.assert_series_equal(posterior, prior)


def test_black_litterman_high_confidence_view_pins_posterior_to_view():
    prior = pd.Series({"A": 0.06, "B": 0.12})
    P = np.array([[1.0, 0.0]])
    Q = np.array([0.20])
    Omega = np.array([[1e-8]])  # near-zero uncertainty

    posterior = black_litterman(prior, BL_COV, P, Q, Omega, tau=0.05)

    assert posterior["A"] == pytest.approx(0.20, abs=1e-3)
    # Correlated asset B must also shift (BL propagates views through
    # the covariance structure, not just onto the viewed asset).
    assert posterior["B"] > prior["B"]


def test_black_litterman_matches_hand_computed_two_asset_example():
    prior = pd.Series({"A": 0.06, "B": 0.12})
    tau = 0.05
    P = np.array([[1.0, 0.0]])
    Q = np.array([0.10])
    Omega = np.array([[0.02]])

    posterior = black_litterman(prior, BL_COV, P, Q, Omega, tau)

    tau_sigma = tau * BL_COV.to_numpy()
    tau_sigma_inv = np.linalg.inv(tau_sigma)
    omega_inv = np.linalg.inv(Omega)
    precision = tau_sigma_inv + P.T @ omega_inv @ P
    expected = np.linalg.inv(precision) @ (
        tau_sigma_inv @ prior.to_numpy() + P.T @ omega_inv @ Q
    )
    np.testing.assert_allclose(posterior.to_numpy(), expected)
