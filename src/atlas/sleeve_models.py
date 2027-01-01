"""Learning models behind the sleeve mix (step 3), refitted each January
on past data only.

- `normality`: small autoencoders learn what the stock market usually
  looks like (course session 8). Each date gets the share of networks
  that can still reconstruct it well; a low share means an unusual market.
- `forecasts`: ridge, extra trees, LightGBM and small neural networks
  predict how each asset will rank against the others 10, 20 and 60
  trading days ahead. The models are weak one by one, so their forecasts
  are averaged.
"""

from __future__ import annotations

import itertools
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, VotingRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .sleeves import ANNUAL, MONTH, momentum, price_index


def _years(dates: pd.DatetimeIndex, first: int) -> list[int]:
    return sorted({d.year for d in dates if d.year >= first})


# --------------------------------------------------------- autoencoders
def market_features(returns: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Daily description of the stock market."""
    f = cfg["sleeve_mix"]["normality"]
    prices = price_index(returns)
    market, price = returns[f["market"]], prices[f["market"]]
    gain = market.clip(lower=0).ewm(alpha=1 / f["rsi_days"]).mean()
    loss = (-market.clip(upper=0)).ewm(alpha=1 / f["rsi_days"]).mean()
    downside = (market.clip(upper=0) ** 2).ewm(halflife=MONTH).mean()
    return pd.DataFrame({
        "vol1": market.rolling(20).std() * np.sqrt(ANNUAL),
        "ret1": price / price.shift(20) - 1,
        "sma50": price / price.rolling(50).mean() - 1,
        "sma200": price / price.rolling(200).mean() - 1,
        "rsi": 100 - 100 / (1 + gain / loss),
        "dvol": np.sqrt(downside * ANNUAL),
        "credit": (prices[f["credit"]] / prices[f["bond"]]).pct_change(63, fill_method=None),
        "corr": market.rolling(63).corr(returns[f["bond"]]),
    })


def normality(returns: pd.DataFrame, dates: pd.DatetimeIndex, cfg: dict) -> pd.Series:
    """Share of autoencoders that see nothing unusual at each date."""
    ncfg = cfg["sleeve_mix"]["normality"]
    features = market_features(returns, cfg).dropna()
    out = pd.Series(1.0, dates)
    for year in _years(dates, ncfg["first_year"]):
        past = features.loc[:f"{year - 1}-12-31"]
        scaler = StandardScaler().fit(past)
        z_past = scaler.transform(past)
        now = dates[dates.year == year]
        z_now = scaler.transform(features.reindex(now).ffill())
        votes = []
        for layers, seed in itertools.product(ncfg["hidden_layers"], ncfg["seeds"]):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                net = MLPRegressor(
                    hidden_layer_sizes=tuple(layers), activation="tanh",
                    max_iter=ncfg["max_iter"], random_state=seed,
                ).fit(z_past, z_past)
            past_error = ((net.predict(z_past) - z_past) ** 2).mean(axis=1)
            error = ((net.predict(z_now) - z_now) ** 2).mean(axis=1)
            votes += [error <= np.quantile(past_error, q) for q in ncfg["quantiles"]]
        out.loc[now] = np.mean(votes, axis=0)
    return out


# ------------------------------------------------------------ forecasts
def forecast_panel(
    returns: pd.DataFrame,
    rf: pd.Series,
    dates: pd.DatetimeIndex,
    class_bucket: pd.Series,
    horizon: int,
    cfg: dict,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """One row per (date, ticker): features known at the date, the rank
    of the next `horizon` days' excess return over volatility, and the
    day on which that outcome is known."""
    cash = cfg["sleeve_mix"]["defensive"]["cash"]
    prices = price_index(returns)
    vol1, vol3, vol12 = (returns.rolling(n).std() * np.sqrt(ANNUAL) for n in (21, 63, 252))
    f = cfg["sleeve_mix"]["normality"]
    asset = {
        f"mom{k}": momentum(prices, k) / (vol12 * np.sqrt(k / 12)) for k in (1, 3, 6, 12)
    }
    asset |= {
        "mom12_1": (prices.shift(MONTH) / prices.shift(ANNUAL) - 1) / vol12,
        "rev1w": (prices / prices.shift(5) - 1) / (vol3 / np.sqrt(52)),
        "sma50": (prices / prices.rolling(50).mean() - 1) / vol3,
        "sma200": (prices / prices.rolling(200).mean() - 1) / vol12,
        "dd1y": (prices / prices.rolling(ANNUAL).max() - 1) / vol12,
        "vol1": vol1,
        "volratio": vol1 / vol12,
        "skew": returns.rolling(126).skew(),
        "corr_market": returns.rolling(126).corr(returns[f["market"]]),
        "corr_bond": returns.rolling(126).corr(returns[f["bond"]]),
    }
    market = market_features(returns, cfg)
    common = {
        "m_vol": market["vol1"], "m_sma200": market["sma200"],
        "m_credit": market["credit"], "m_corr": market["corr"],
        "m_bond": momentum(prices, 6)[f["bond"]],
        "m_term": (prices[f["long_bond"]] / prices[f["bond"]]).pct_change(63, fill_method=None),
    }
    names = [c for c in returns.columns if c != cash]
    rows = pd.concat(
        {k: v.loc[dates, names].stack(future_stack=True) for k, v in asset.items()}, axis=1
    )
    day, ticker = rows.index.get_level_values(0), rows.index.get_level_values(1)
    for name, series in common.items():
        rows[name] = series.reindex(day).to_numpy()
    buckets = class_bucket.reindex(names)
    for bucket in buckets.unique():
        rows[f"b_{bucket}"] = (buckets.reindex(ticker) == bucket).astype(float).to_numpy()
    cash_index = (1.0 + rf.reindex(returns.index).fillna(0.0)).cumprod()
    cash_ahead = cash_index.shift(-horizon) / cash_index - 1
    ahead = (prices.shift(-horizon) / prices - 1).sub(cash_ahead, axis=0) / vol3
    target = (ahead.loc[dates, names].rank(axis=1, pct=True) - 0.5).stack(future_stack=True)
    known = pd.Series(returns.index, returns.index).shift(-horizon).reindex(day)
    return rows, target, pd.Series(known.to_numpy(), rows.index)


def make_model(name: str, seed: int = 0):
    """The four model types, deliberately simple and strongly regularised."""
    if name == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=1000.0))
    if name == "extra_trees":
        return ExtraTreesRegressor(
            150, max_depth=6, min_samples_leaf=100, max_features=0.5, random_state=seed
        )
    if name == "lightgbm":
        from lightgbm import LGBMRegressor

        return LGBMRegressor(
            n_estimators=150, learning_rate=0.03, num_leaves=8, min_child_samples=200,
            subsample=0.7, subsample_freq=1, colsample_bytree=0.6, reg_lambda=10,
            random_state=seed, n_jobs=1, verbose=-1,
        )
    if name == "neural_net":
        return make_pipeline(StandardScaler(), VotingRegressor([
            (f"net{i}", MLPRegressor(
                hidden_layer_sizes=(16, 8), alpha=1.0, learning_rate_init=2e-3,
                max_iter=25, early_stopping=True, random_state=seed + i,
            )) for i in range(5)
        ]))
    raise ValueError(f"unknown model {name!r}")


def _fit_year(job) -> pd.Series:
    name, rows, target, known, year = job
    day = rows.index.get_level_values(0)
    complete = rows.notna().all(axis=1).to_numpy()
    train = complete & target.notna().to_numpy() & (known < pd.Timestamp(f"{year}-01-01")).to_numpy()
    now = complete & (day.year == year)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model = make_model(name).fit(rows[train].to_numpy(), target[train].to_numpy())
    return pd.Series(model.predict(rows[now].to_numpy()), rows.index[now])


def forecasts(
    returns: pd.DataFrame,
    rf: pd.Series,
    dates: pd.DatetimeIndex,
    class_bucket: pd.Series,
    cfg: dict,
    workers: int = 1,
) -> pd.DataFrame:
    """Average rank forecast per (decision date, ticker). Every model and
    horizon is first put on the same scale with `forecast.scale_until`."""
    fcfg = cfg["sleeve_mix"]["forecast"]
    years = _years(dates, fcfg["first_year"])
    jobs, setups = [], []
    for horizon, with_market in itertools.product(fcfg["horizon_days"], (True, False)):
        rows, target, known = forecast_panel(returns, rf, dates, class_bucket, horizon, cfg)
        if not with_market:
            rows = rows[[c for c in rows if not c.startswith(("m_", "b_"))]]
        for name, year in itertools.product(fcfg["models"], years):
            jobs.append((name, rows, target, known, year))
            setups.append((horizon, with_market, name))
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            parts = list(pool.map(_fit_year, jobs))
    else:
        parts = [_fit_year(job) for job in jobs]

    def scaled(frame: pd.DataFrame) -> pd.DataFrame:
        return frame / frame.loc[:fcfg["scale_until"]].stack().std()

    by_setup: dict[tuple, list[pd.Series]] = {}
    for setup, part in zip(setups, parts):
        by_setup.setdefault(setup, []).append(part)
    by_panel: dict[tuple, list[pd.DataFrame]] = {}
    for (horizon, with_market, _), series in by_setup.items():
        frame = pd.concat(series).unstack().sort_index()
        by_panel.setdefault((horizon, with_market), []).append(scaled(frame))
    panels = [scaled(sum(frames) / len(frames)) for frames in by_panel.values()]
    return (sum(panels) / len(panels)).reindex(index=dates, columns=returns.columns)
