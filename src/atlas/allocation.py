"""Optimizers (L3): classical books, now with Black-Litterman fusion.

Stage 2: max_sharpe, gmv, risk_parity, hrp, tracking_error_min,
efficient_frontier, permanent, sixty_forty, utility_select, plus the
mean/covariance helpers they share.

Stage 3 addition: apply_defensive_tilt, for the regime-conditional
risk-off tilt wired in strategy.py (S7).

Stage 8 addition: equilibrium_returns, black_litterman -- fuse
views.py's (P, Q, Omega) with an equilibrium prior into one posterior
expected-return vector, replacing every naive additive-tilt
combination used since stage 3 (PROJECT_STRUCTURE.md 5.1: "until here,
views can combine naively; BL formalizes it").

Stage 11 addition: max_sharpe's `exclude` parameter. rf=0 combined
with a near-zero-vol cash proxy makes the max-Sharpe objective
degenerate (cash's implied Sharpe is enormous regardless of its actual
expected return), pulling the book toward cash by construction of the
objective, not because of any view -- see max_sharpe's docstring.

Stage 11 Step 6 (ANALYSIS_V3.md Sec 4/6.2) addition:
implied_risk_aversion -- an optional, self-calibrating alternative to
a fixed `black_litterman.delta`, since a constant equity-calibrated
delta applied to a lower-volatility multi-asset "market" proxy
understates the equilibrium risk premium once real (non-zero) rates
are priced in.

All functions return pd.Series of weights indexed by ticker:
weights >= 0, sum to 1. Constraints (long-only, per-asset cap) come
from config; covariance from Ledoit-Wolf shrinkage by default.

Public API (stage 2):
    mean_returns(returns) -> pd.Series
    covariance_matrix(returns, method) -> pd.DataFrame
    max_sharpe(mu, cov, cfg, rf=0.0, exclude=None) -> weights  # SLSQP (S2/S3)
    gmv(cov, cfg) -> weights                      # S5
    risk_parity(cov, cfg) -> weights              # S5 risk contributions
    hrp(returns, cfg) -> weights                  # S4 dendrogram
    tracking_error_min(cov, benchmark, cfg) -> weights   # S2
    efficient_frontier(mu, cov, cfg) -> pd.DataFrame     # S2/S3
    permanent(class_bucket, cap=None) -> weights
    sixty_forty(class_bucket, cap=None) -> weights
    utility_select(candidates, mu, cov, risk_aversion, rf=0.0) -> (name, w)
    cap_and_renormalize(weights, cap) -> weights   # waterfall re-cap, reused
                                                    # by hrp and every tilt

Public API (stage 3):
    apply_defensive_tilt(weights, class_bucket, tilt, cfg) -> weights

Public API (stage 8):
    equilibrium_returns(market_weights, cov, delta) -> pd.Series  # Pi
    black_litterman(prior, cov, P, Q, Omega, tau) -> pd.Series    # mu_BL

Public API (stage 11 Step 6):
    implied_risk_aversion(market_returns, rf, periods_per_year,
                           fallback) -> float
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage
from scipy.optimize import minimize
from scipy.spatial.distance import squareform
from sklearn.covariance import LedoitWolf

from .metrics import ann_return, ann_vol, portfolio_vol, utility

TRADING_DAYS_PER_YEAR = 252

logger = logging.getLogger(__name__)

# Numerical solver settings, not strategy parameters. SLSQP's default
# ftol (1e-6) is an ABSOLUTE tolerance on the objective: an annualized
# variance is ~1e-4 to 1e-2, so an unscaled variance objective stops
# early. Every variance objective here is divided by `_variance_scale`
# and solved to this tighter tolerance.
_SLSQP_OPTIONS = {"ftol": 1e-12, "maxiter": 1000}


def _variance_scale(cov_vals: np.ndarray) -> float:
    """Average asset variance, used to make objectives unit-free."""
    return float(np.mean(np.diag(cov_vals)))


def _warn_if_unconverged(result, name: str) -> None:
    if not result.success:
        logger.warning("%s did not converge: %s", name, result.message)


def mean_returns(
    returns: pd.DataFrame, periods_per_year: int = TRADING_DAYS_PER_YEAR
) -> pd.Series:
    """Annualized mean return per asset (reuses metrics.ann_return)."""
    return returns.apply(
        lambda col: ann_return(col.dropna(), periods_per_year)
    )


def covariance_matrix(
    returns: pd.DataFrame,
    method: str = "ledoit_wolf",
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> pd.DataFrame:
    """Annualized asset covariance. `method`:
      - 'ledoit_wolf' (shrunk, the config default): sklearn's plain
        Ledoit-Wolf on raw returns. Its shrinkage target is average
        variance x identity, which in a universe where variances
        differ by ~1000x (e.g. a T-bill ETF vs. silver) pulls every
        asset's variance toward that single global average -- even a
        few percent shrinkage can inflate a near-zero-vol asset's
        variance by an order of magnitude (ANALYSIS_V4 Sec 2.4: BIL
        measured ~12.8x).
      - 'ledoit_wolf_corr': shrink the CORRELATION matrix instead --
        standardize returns by their own sample vol (so every column
        has ~unit variance, making the shrinkage target's average
        variance ~1 regardless of the universe's actual vol spread),
        Ledoit-Wolf that, then rescale by the outer product of sample
        vols to restore each asset's own variance exactly. Shrinkage
        now only pulls CORRELATIONS toward 0, never a low-vol asset's
        variance toward the universe average.
      - 'sample': plain sample covariance, no shrinkage.
    """
    if method == "ledoit_wolf":
        cov = LedoitWolf().fit(returns.values).covariance_
    elif method == "ledoit_wolf_corr":
        std = returns.std(ddof=1).to_numpy()
        standardized = returns.to_numpy() / std
        corr_shrunk = LedoitWolf().fit(standardized).covariance_
        cov = np.outer(std, std) * corr_shrunk
    elif method == "sample":
        cov = returns.cov().values
    else:
        raise ValueError(f"Unknown covariance method: {method}")
    cov = cov * periods_per_year
    return pd.DataFrame(cov, index=returns.columns, columns=returns.columns)


def _sum_to_one() -> dict:
    return {"type": "eq", "fun": lambda w: w.sum() - 1.0}


def _renormalize(x: np.ndarray, tickers: pd.Index) -> pd.Series:
    """Clip tiny negative SLSQP residuals and rescale to sum exactly 1."""
    w = pd.Series(np.clip(x, 0.0, None), index=tickers)
    return w / w.sum()


def max_sharpe(
    mu: pd.Series,
    cov: pd.DataFrame,
    cfg: dict,
    rf: float = 0.0,
    exclude: list[str] | None = None,
) -> pd.Series:
    """Max-Sharpe weights via SLSQP (S2/S3).

    `exclude`, if given, removes those tickers from the optimization
    universe entirely (weight forced to 0 in the returned Series,
    still indexed over all of `mu`). Use this for a near-zero-vol cash
    proxy: at rf=0, cash's implied Sharpe in this objective is
    enormous regardless of its actual expected return, so the
    optimizer piles into it up to the per-asset cap by construction of
    the objective, not because of any view (stage 11 finding). GMV and
    Risk Parity don't have this degeneracy (their objectives reward
    low vol directly, not a return/vol ratio against rf=0) and are
    left free to hold cash as a genuine defensive asset.

    Deliberately left at SLSQP's default tolerance, unlike the variance
    objectives below. This objective is unit-free and already converges
    to within ~0.002% of the best Sharpe, but it is FLAT in the cash
    weight when excess returns are used (cash has ~0 excess return and
    ~0 vol). Tightening the tolerance moves cash from ~4% to ~18% and
    cuts book volatility from ~9.6% to ~8.3% for no measurable Sharpe
    gain. How much risk to run is a strategy decision that needs its own
    pre-registered test, not a by-product of a solver setting
    (docs/SOLVER_FIX.md).
    """
    tickers = mu.index
    active = tickers.difference(exclude) if exclude else tickers
    cov_vals = cov.loc[active, active].values
    mu_vals = mu.loc[active].values
    cap = cfg["constraints"]["per_asset_cap"]
    n = len(active)

    def neg_sharpe(w: np.ndarray) -> float:
        ret = w @ mu_vals - rf
        vol = np.sqrt(w @ cov_vals @ w)
        return 0.0 if vol < 1e-12 else -ret / vol

    result = minimize(
        neg_sharpe,
        np.full(n, 1.0 / n),
        method="SLSQP",
        bounds=[(0.0, cap)] * n,
        constraints=(_sum_to_one(),),
    )
    _warn_if_unconverged(result, "max_sharpe")
    weights = _renormalize(result.x, active)
    return weights.reindex(tickers).fillna(0.0)


def gmv(cov: pd.DataFrame, cfg: dict) -> pd.Series:
    """Global minimum-variance weights via SLSQP (S5)."""
    tickers = cov.index
    cov_vals = cov.values
    cap = cfg["constraints"]["per_asset_cap"]
    n = len(tickers)

    scale = _variance_scale(cov_vals)

    result = minimize(
        lambda w: w @ cov_vals @ w / scale,
        np.full(n, 1.0 / n),
        method="SLSQP",
        bounds=[(0.0, cap)] * n,
        constraints=(_sum_to_one(),),
        options=_SLSQP_OPTIONS,
    )
    _warn_if_unconverged(result, "gmv")
    return _renormalize(result.x, tickers)


def risk_contribution_shares(
    weights: pd.Series, cov: pd.DataFrame
) -> pd.Series:
    """Each asset's share of portfolio variance: w_i (Sigma w)_i /
    (w' Sigma w). Sums to 1; all equal to 1/n at exact risk parity."""
    w = weights.reindex(cov.index).fillna(0.0).to_numpy()
    marginal = cov.to_numpy() @ w
    return pd.Series(w * marginal / (w @ marginal), index=cov.index)


def risk_parity(cov: pd.DataFrame, cfg: dict) -> pd.Series:
    """Weights equalizing per-asset risk contributions (S5).

    The objective works on risk contribution SHARES (fractions of
    portfolio variance), not raw contributions. Raw squared deviations
    on a multi-asset covariance are ~1e-6 or smaller, below SLSQP's
    default tolerance, so the previous version stopped at its starting
    point and returned exact equal weights on every date (found
    2027-01-01). When the per-asset cap binds (e.g. a T-bill ETF),
    exact parity is infeasible and this is the least-squares closest
    feasible book.
    """
    tickers = cov.index
    cov_vals = cov.values
    cap = cfg["constraints"]["per_asset_cap"]
    n = len(tickers)

    def objective(w: np.ndarray) -> float:
        marginal = cov_vals @ w
        shares = w * marginal / (w @ marginal)
        return float(n * np.sum((shares - 1.0 / n) ** 2))

    # Inverse-vol start: exact parity when correlations are equal.
    inverse_vol = 1.0 / np.sqrt(np.diag(cov_vals))
    start = cap_and_renormalize(
        pd.Series(inverse_vol / inverse_vol.sum(), index=tickers), cap
    ).to_numpy()

    result = minimize(
        objective,
        start,
        method="SLSQP",
        # strictly positive lower bound: risk contributions need w > 0
        bounds=[(1e-6, cap)] * n,
        constraints=(_sum_to_one(),),
        options=_SLSQP_OPTIONS,
    )
    _warn_if_unconverged(result, "risk_parity")
    return _renormalize(result.x, tickers)


def tracking_error_min(
    cov: pd.DataFrame, benchmark_weights: pd.Series, cfg: dict
) -> pd.Series:
    """Weights minimizing tracking-error variance vs a benchmark (S2)."""
    tickers = cov.index
    cov_vals = cov.values
    benchmark = benchmark_weights.reindex(tickers).fillna(0.0).values
    cap = cfg["constraints"]["per_asset_cap"]
    n = len(tickers)

    scale = _variance_scale(cov_vals)

    def tracking_variance(w: np.ndarray) -> float:
        active = w - benchmark
        return float(active @ cov_vals @ active) / scale

    result = minimize(
        tracking_variance,
        benchmark.copy(),
        method="SLSQP",
        bounds=[(0.0, cap)] * n,
        constraints=(_sum_to_one(),),
        options=_SLSQP_OPTIONS,
    )
    _warn_if_unconverged(result, "tracking_error_min")
    return _renormalize(result.x, tickers)


def efficient_frontier(
    mu: pd.Series, cov: pd.DataFrame, cfg: dict, n_points: int = 25
) -> pd.DataFrame:
    """Minimum-variance weights across a grid of target returns spanning
    the achievable range (S2/S3). Returns columns: target_return, ret, vol."""
    tickers = mu.index
    cov_vals = cov.loc[tickers, tickers].values
    mu_vals = mu.values
    cap = cfg["constraints"]["per_asset_cap"]
    n = len(tickers)
    scale = _variance_scale(cov_vals)
    bounds = [(0.0, cap)] * n
    x0 = np.full(n, 1.0 / n)

    rows = []
    for target in np.linspace(mu.min(), mu.max(), n_points):
        constraints = (
            _sum_to_one(),
            {"type": "eq", "fun": lambda w, t=target: w @ mu_vals - t},
        )
        result = minimize(
            lambda w: w @ cov_vals @ w / scale,
            x0,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options=_SLSQP_OPTIONS,
        )
        if not result.success:
            continue
        w = _renormalize(result.x, tickers).values
        rows.append(
            {
                "target_return": target,
                "ret": float(w @ mu_vals),
                "vol": float(np.sqrt(w @ cov_vals @ w)),
            }
        )
    return pd.DataFrame(rows)


def _corr_to_dist(corr: pd.DataFrame) -> pd.DataFrame:
    return np.sqrt(0.5 * (1.0 - corr))


def _quasi_diagonalize(link: np.ndarray) -> list[int]:
    """Order leaves so the correlation matrix is (quasi-)block-diagonal
    along the dendrogram, by walking linkage merges bottom-up (HRP)."""
    link = link.astype(int)
    num_items = link[-1, 3]
    sort_ix = pd.Series([link[-1, 0], link[-1, 1]])
    while sort_ix.max() >= num_items:
        sort_ix.index = range(0, sort_ix.shape[0] * 2, 2)
        clusters = sort_ix[sort_ix >= num_items]
        i = clusters.index
        j = clusters.values - num_items
        sort_ix[i] = link[j, 0]
        df0 = pd.Series(link[j, 1], index=i + 1)
        sort_ix = pd.concat([sort_ix, df0]).sort_index()
        sort_ix.index = range(sort_ix.shape[0])
    return sort_ix.tolist()


def _cluster_variance(cov: pd.DataFrame, items: list[str]) -> float:
    sub = cov.loc[items, items]
    inv_var = 1.0 / np.diag(sub)
    inv_var /= inv_var.sum()
    return float(inv_var @ sub.values @ inv_var)


def _recursive_bisection(
    cov: pd.DataFrame, ordered_tickers: list[str]
) -> pd.Series:
    weights = pd.Series(1.0, index=ordered_tickers)
    clusters = [ordered_tickers]
    while clusters:
        clusters = [
            c[start:end]
            for c in clusters
            for start, end in ((0, len(c) // 2), (len(c) // 2, len(c)))
            if len(c) > 1
        ]
        for i in range(0, len(clusters), 2):
            left, right = clusters[i], clusters[i + 1]
            var_left = _cluster_variance(cov, left)
            var_right = _cluster_variance(cov, right)
            alpha = 1.0 - var_left / (var_left + var_right)
            weights[left] *= alpha
            weights[right] *= 1.0 - alpha
    return weights


def cap_and_renormalize(weights: pd.Series, cap: float) -> pd.Series:
    """Clip anything above `cap` and redistribute the excess pro rata
    across uncapped assets, iterating to convergence (waterfall cap).

    Vanilla HRP has no box constraints: its recursive bisection can
    concentrate heavily in a low-variance asset (e.g. a T-bill ETF),
    which would violate the same per-asset cap every other book in
    this module respects.

    Known limitation: redistribution is pro rata to each uncapped
    asset's CURRENT weight, so an asset already at exactly zero never
    receives any of the redistributed excess. With few assets and an
    extreme, artificial excess (confirmed while testing a tilt
    wrapper: a large enough tilt clipped one asset to zero, then two
    assets alone couldn't hold the remainder under the cap), this can
    oscillate rather than converge within `len(weights)` iterations.
    Not an issue at the realistic scale this module is actually used
    at (~20 assets, modest tilts), but a real edge case if a caller
    ever passes something more extreme.
    """
    w = weights.astype(float).copy()
    for _ in range(len(w)):
        over = w > cap
        if not over.any():
            break
        excess = (w[over] - cap).sum()
        w[over] = cap
        under = ~over
        room = w[under].sum()
        if room <= 1e-12:
            break
        w[under] += excess * (w[under] / room)
    return w / w.sum()


def hrp(returns: pd.DataFrame, cfg: dict) -> pd.Series:
    """Hierarchical Risk Parity weights (Lopez de Prado, S4): cluster
    assets by correlation distance, order leaves quasi-diagonally,
    allocate top-down by inverse-variance recursive bisection, then
    apply the per-asset cap (S4 dendrogram)."""
    tickers = list(returns.columns)
    cap = cfg["constraints"]["per_asset_cap"]
    if len(tickers) == 1:
        return pd.Series({tickers[0]: 1.0})

    corr = returns.corr()
    cov = returns.cov()
    dist = _corr_to_dist(corr)
    condensed = squareform(dist.values, checks=False)
    link = linkage(condensed, method="single")
    ordered = [tickers[i] for i in _quasi_diagonalize(link)]
    weights = _recursive_bisection(cov, ordered)
    weights = weights.reindex(returns.columns)
    return cap_and_renormalize(weights, cap)


def _bucket_equal_weight(
    class_bucket: pd.Series, bucket: str, total_weight: float
) -> pd.Series:
    members = class_bucket[class_bucket == bucket].index
    if len(members) == 0:
        raise ValueError(
            f"No tickers found for asset-class bucket '{bucket}'"
        )
    return pd.Series(total_weight / len(members), index=members)


def permanent(
    class_bucket: pd.Series, cap: float | None = None
) -> pd.Series:
    """Permanent Portfolio benchmark: 25% each into equity,
    fixed_income, commodity, and cash, split equally within each
    bucket (S4).

    `cap`, if given (stage 11 Tier 3, DIAGNOSTIC.md Sec 5.2 item 1/
    action 8), applies `cap_and_renormalize` so a thin bucket (e.g.
    `cash` = a single ticker) can't sit above the same per-asset cap
    every optimizer in this module already respects. Defaults to None
    (uncapped, the pre-Tier-3 behavior) because `permanent()` is also
    used internally as the Black-Litterman equilibrium-weight proxy
    (`strategy.black_litterman_strategy`/`bucket_black_litterman_
    strategy`) -- capping there would change the strategy's own
    equilibrium prior, not just this benchmark's reported weights, so
    callers must opt in explicitly."""
    parts = [
        _bucket_equal_weight(class_bucket, "equity", 0.25),
        _bucket_equal_weight(class_bucket, "fixed_income", 0.25),
        _bucket_equal_weight(class_bucket, "commodity", 0.25),
        _bucket_equal_weight(class_bucket, "cash", 0.25),
    ]
    weights = pd.concat(parts)
    weights = weights.reindex(class_bucket.index).fillna(0.0)
    if cap is not None:
        weights = cap_and_renormalize(weights, cap)
    return weights


def sixty_forty(
    class_bucket: pd.Series, cap: float | None = None
) -> pd.Series:
    """60/40 benchmark: 60% equity, 40% fixed income, split equally
    within each bucket (S1/S5). `cap`, if given, applies
    `cap_and_renormalize` -- see `permanent`'s docstring; defaults to
    None (uncapped, the pre-Tier-3 behavior)."""
    parts = [
        _bucket_equal_weight(class_bucket, "equity", 0.60),
        _bucket_equal_weight(class_bucket, "fixed_income", 0.40),
    ]
    weights = pd.concat(parts)
    weights = weights.reindex(class_bucket.index).fillna(0.0)
    if cap is not None:
        weights = cap_and_renormalize(weights, cap)
    return weights


def utility_select(
    candidates: dict[str, pd.Series],
    mu: pd.Series,
    cov: pd.DataFrame,
    risk_aversion: float,
    rf: float = 0.0,
) -> tuple[str, pd.Series]:
    """Pick the candidate book with the highest mean-variance utility
    U = (E[r] - rf) - 0.5*A*sigma^2 (S1/S3). `rf` defaults to 0
    (compares on total return); pass the prevailing risk-free rate to
    compare candidates on excess return instead."""
    best_name, best_utility, best_weights = None, -np.inf, None
    for name, weights in candidates.items():
        w = weights.reindex(mu.index).fillna(0.0)
        exp_ret = float(w @ mu)
        vol = portfolio_vol(w, cov)
        u = utility(exp_ret, vol, risk_aversion, rf=rf)
        if u > best_utility:
            best_name, best_utility, best_weights = name, u, w
    return best_name, best_weights


def apply_defensive_tilt(
    weights: pd.Series,
    class_bucket: pd.Series,
    tilt: dict[str, float],
    cfg: dict,
) -> pd.Series:
    """Add an additive risk-off tilt to specific asset-class buckets
    (e.g. + fixed_income, + commodity), funded pro rata out of every
    other bucket, then re-apply the per-asset cap (S7 regime-
    conditional caps)."""
    w = weights.reindex(class_bucket.index).fillna(0.0).astype(float)
    total_tilt = sum(tilt.values())

    for bucket, add in tilt.items():
        members = class_bucket[class_bucket == bucket].index
        if len(members) == 0:
            raise ValueError(f"No tickers found for bucket '{bucket}'")
        current = w[members].sum()
        if current > 1e-12:
            w[members] += add * (w[members] / current)
        else:
            w[members] += add / len(members)

    other_members = class_bucket[~class_bucket.isin(tilt.keys())].index
    other_total = w[other_members].sum()
    if other_total > 1e-12:
        w[other_members] -= total_tilt * (w[other_members] / other_total)

    cap = cfg["constraints"]["per_asset_cap"]
    return cap_and_renormalize(w.clip(lower=0.0), cap)


def implied_risk_aversion(
    market_returns: pd.Series,
    rf: float = 0.0,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
    fallback: float = 2.5,
) -> float:
    """Self-calibrating risk-aversion coefficient (S1 CAPM / S4 BL
    reverse optimization, ANALYSIS_V3.md Sec 4/6.2): delta = (market
    excess return) / (market variance), computed from a trailing
    return series of the SAME market proxy `equilibrium_returns`
    prices (e.g. a portfolio held at `market_weights`, via
    `portfolio_return`) -- not a fixed constant.

    `delta=2.5` (the textbook default this project used through S11
    Step 5) is calibrated for an equity market portfolio. This
    project's "market" is the Permanent Portfolio proxy (~25% equity,
    ~8% vol), and a fixed equity-calibrated delta on a much
    lower-volatility multi-asset market understates the implied
    equilibrium risk premium -- harmless near rf=0 (masked through
    most of 2010-2021), but at real ~4-5% rates it can push
    equilibrium expected returns for most assets below cash, which
    the max-Sharpe objective then chases anyway (a ratio, not a
    level, so it returns a book even when every numerator is
    negative). Recomputing delta from the trailing window's own
    excess return and variance keeps the equilibrium-return CALIBRATION
    self-consistent with whatever rate regime is currently prevailing,
    instead of frozen at a value that was only ever right for one of
    them.

    Falls back to `fallback` (the fixed default) when the trailing
    window's variance is too small to divide by (e.g. a very short or
    unnaturally calm window) -- a degenerate self-calibration is worse
    than the textbook constant, not better.
    """
    ann_ret = ann_return(market_returns, periods_per_year)
    ann_variance = ann_vol(market_returns, periods_per_year) ** 2
    if ann_variance < 1e-8:
        return fallback
    return (ann_ret - rf) / ann_variance


def equilibrium_returns(
    market_weights: pd.Series, cov: pd.DataFrame, delta: float
) -> pd.Series:
    """Reverse-optimization implied equilibrium returns (S4):
    Pi = delta * Sigma * w_mkt. `market_weights` stands in for "the
    market" -- with no true cap-weighted data for an unrestricted,
    multi-asset-class universe, the caller passes an asset-class-level
    proxy (this project uses `permanent()`, matching notebook 08's
    "equilibrium returns from asset-class weights")."""
    tickers = market_weights.index
    sigma = cov.loc[tickers, tickers].to_numpy()
    w = market_weights.to_numpy()
    return pd.Series(delta * sigma @ w, index=tickers)


def black_litterman(
    prior: pd.Series,
    cov: pd.DataFrame,
    P: np.ndarray | None,
    Q: np.ndarray | None,
    Omega: np.ndarray | None,
    tau: float,
) -> pd.Series:
    """Black-Litterman posterior expected returns (S4): fuse the
    equilibrium prior with views (P, Q, Omega) from views.py. With no
    views at all (P is None or empty -- e.g. a neutral posture and no
    V2/V3 signal fired that week), the posterior is just the prior."""
    if P is None or len(P) == 0:
        return prior.copy()

    tickers = prior.index
    sigma = cov.loc[tickers, tickers].to_numpy()
    pi = prior.to_numpy()
    tau_sigma_inv = np.linalg.inv(tau * sigma)
    omega_inv = np.linalg.inv(Omega)

    posterior_precision = tau_sigma_inv + P.T @ omega_inv @ P
    posterior_cov = np.linalg.inv(posterior_precision)
    posterior_mean = posterior_cov @ (tau_sigma_inv @ pi + P.T @ omega_inv @ Q)

    return pd.Series(posterior_mean, index=tickers)
