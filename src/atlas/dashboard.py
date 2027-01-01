"""The public weekly dashboard: one self-contained HTML page.

Reads what the live runs already recorded (`live/`, including archived
records) and the official backtest (`reports/results/`), turns each
week's diagnostics into plain English, and fills `dashboard.html`. It
measures and explains; it never decides anything.

Public API:
    collect(cfg, live_dir=None, results_dir=None, built_on=None) -> dict
    headline(week, previous) -> str
    explain(week, diagnostics) -> list[dict]
    render(data, out_path) -> Path
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .data import PROJECT_ROOT
from .report import _NAMES

TEMPLATE = Path(__file__).with_name("dashboard.html")
CLASS_ORDER = ["equity", "fixed_income", "commodity", "real_estate", "cash"]

_POSTURE_WORD = {
    "risk_on": "confident", "neutral": "neutral", "risk_off": "cautious",
}
_BOOK = {
    "black_litterman": "the one built from the model's own market views",
    "gmv": "the one with the lowest risk",
    "risk_parity": "the balanced one, where each ETF adds the same risk",
}
_WINDOWS = {
    "full": ("2014 to 2026", "2014-01-01", None),
    "in_sample_2014_2021": ("2014 to 2021", "2014-01-01", "2021-12-31"),
    "development_2022_on": ("2022 to 2026", "2022-01-01", None),
}
_CLASS_WORD = {
    "equity": "stocks", "fixed_income": "bonds", "commodity": "commodities",
    "real_estate": "real estate", "cash": "cash",
}
_STRATEGIES = {
    "atlas": "atlas", "buy_and_hold_SPY": "spy", "permanent": "permanent",
}


def _pct(x: float, digits: int = 0) -> str:
    """12% for 0.12; a proper minus sign for negatives."""
    text = f"{abs(x) * 100:.{digits}f}%"
    negative = x < 0 and float(text[:-1]) != 0
    return ("\u2212" if negative else "") + text


def _and(items: list[str]) -> str:
    if len(items) < 2:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def _clean(x) -> float | None:
    return None if x is None or pd.isna(x) else round(float(x), 6)


def class_shares(weights: dict[str, float], classes: dict[str, str]) -> dict:
    """Total weight of each asset class."""
    out = {c: 0.0 for c in CLASS_ORDER}
    for ticker, w in weights.items():
        out[classes[ticker]] += w
    return out


def headline(week: dict, previous: dict | None) -> str:
    """The week in one sentence, from its posture and its portfolio."""
    shares = class_shares(week["weights"], week["classes"])
    if shares["cash"] >= 0.25:
        return f"Atlas keeps {_pct(shares['cash'])} in cash"
    word = _POSTURE_WORD.get(week["posture"], "neutral")
    same = previous is not None and previous["posture"] == week["posture"]
    verb = "stays" if same or previous is None else "turns"
    return f"Atlas {verb} {word}, with {_pct(shares['equity'])} in stocks"


def explain(week: dict, diagnostics: dict) -> list[dict]:
    """The week's decision as question and answer, in the order the
    strategy takes it. `mark` is the one figure worth seeing first."""
    bl = diagnostics.get("black_litterman", {})
    regime = bl.get("regime", {})
    profile = regime.get("state_profiles", {}).get(
        str(regime.get("current_state")), {}
    )
    word = _POSTURE_WORD.get(regime.get("posture"), "neutral")
    steps = []

    text = "There was not enough data to read the market, so it stays neutral."
    if profile:
        text = (
            "The model compares world stock markets with their past. In the "
            "periods that look like now, stocks returned "
            f"{_pct(profile['mean_return'])} a year, with a volatility of "
            f"{_pct(profile['vol'])}."
        )
    steps.append({
        "q": "How does the market look?", "mark": word.capitalize(),
        "text": text,
    })

    chosen = bl.get("gate", {}).get("selected")
    book = bl.get("candidate_books", {}).get(chosen, {}).get("weights", {})
    shares = class_shares(
        {t: float(w) for t, w in book.items()}, week["classes"]
    )
    label = {"black_litterman": "Model views", "gmv": "Lowest risk",
             "risk_parity": "Balanced risk"}.get(chosen, "None")
    described = _BOOK.get(chosen, "none")
    if book and max(book.values()) - min(book.values()) < 1e-6:
        label, described = "Equal parts", "the one with equal parts"
    parts = [
        f"{_pct(w)} {_CLASS_WORD[c]}" for c, w in shares.items() if w >= 0.005
    ]
    steps.append({
        "q": "Which portfolio does it aim for?", "mark": label,
        "text": (
            "It builds three candidates and scores their expected return "
            f"against their risk. The winner is {described}: {_and(parts)}."
        ),
    })

    trend = (diagnostics.get("overlays") or {}).get("trend_filter")
    if trend is None:
        steps.append({
            "q": "Is anything falling?", "mark": "Not used yet",
            "text": "The trend filter was added in version 2.",
        })
    else:
        sold = [t for t, w in trend["sold"].items() if w >= 0.0005]
        if sold:
            shown = sold if len(sold) <= 8 else sold[:6]
            rest = len(sold) - len(shown)
            names = _and(shown + ([f"{rest} more"] if rest else []))
            text = (
                f"{names} {'is' if len(sold) == 1 else 'are'} below "
                f"{'its' if len(sold) == 1 else 'their'} "
                f"{trend['lookback_days']}-day average. The target replaces "
                "them with Treasury bills."
            )
        else:
            text = (
                f"Every ETF is above its {trend['lookback_days']}-day "
                "average, so nothing is replaced."
            )
        steps.append({
            "q": "Is anything falling?", "text": text,
            "mark": f"{_pct(trend['moved_to_cash'])} to cash",
        })

    anomaly = diagnostics.get("anomaly", {})
    if anomaly.get("recon_error") is not None:
        fired = bool(anomaly.get("fired"))
        text = (
            "A neural network trained on normal markets scores how unusual "
            f"this week is: {anomaly['recon_error']:.1f}, with an alarm at "
            f"{anomaly['threshold']:.1f}."
        )
        if fired:
            text += " The target switches to the lowest-risk portfolio."
        if week.get("note"):
            text += " " + week["note"]
        steps.append({
            "q": "Is anything unusual?", "text": text,
            "mark": "Alarm" if fired else "Normal",
        })

    turnover = diagnostics["turnover"]
    wanted, done = turnover["wanted_one_way"], turnover["executed_one_way"]
    if diagnostics.get("is_funding"):
        text = "First week of the record: the whole portfolio is bought."
    elif turnover.get("skipped"):
        text = "The change was too small to be worth its cost, so it waits."
    elif turnover.get("cap_binding"):
        text = (
            f"Reaching the target would mean moving {_pct(wanted, 1)} of the "
            f"portfolio. Atlas never moves more than {_pct(turnover['cap'])} "
            "a week, to keep costs low, so it gets there step by step."
        )
    else:
        text = "The portfolio reaches its target this week."
    steps.append({
        "q": "How much does it trade?", "mark": _pct(done, 1), "text": text,
    })
    return steps


def _benchmark_return(
    diagnostics: dict, trades: pd.DataFrame, previous: pd.Series | None,
    book_return: float | None, ticker: str,
) -> float | None:
    """The S&P 500 ETF's return over the week. Recorded since version 2;
    before that, recovered from how its weight drifted in the book."""
    recorded = diagnostics.get("performance", {}).get("benchmark_return")
    if recorded is not None:
        return recorded
    if previous is None or book_return is None or previous[ticker] < 1e-4:
        return None
    drift = trades["current"][ticker] / previous[ticker]
    return float(drift * (1.0 + book_return) - 1.0)


def _record(version: dict, index: int, live_dir: Path, cfg: dict) -> tuple:
    """(weeks, last run) of one live record."""
    base = live_dir / version["folder"]
    if not (base / "history.csv").exists():
        return [], None
    history = pd.read_csv(base / "history.csv")
    notes = cfg["dashboard"].get("week_notes") or {}
    benchmark = cfg["dashboard"]["benchmark_ticker"]
    weeks, previous, previous_week = [], None, None
    for row in history[history["status"] == "ok"].itertuples():
        folder = base / "weekly" / row.as_of
        diagnostics = json.loads(
            (folder / "diagnostics.json").read_text(encoding="utf-8")
        )
        trades = pd.read_csv(folder / "trades.csv", index_col="ticker")
        weights = pd.read_csv(
            folder / "allocation.csv", index_col="ticker"
        )["weight"]
        gross = _clean(row.book_return)
        week = {
            "date": row.as_of,
            "version": index,
            "weights": {t: round(float(w), 5) for t, w in weights.items()},
            "target": {
                t: round(float(w), 5) for t, w in trades["target"].items()
            },
            "trade": {
                t: round(float(w), 5) for t, w in trades["trade"].items()
            },
            "classes": diagnostics["class_bucket"],
            "posture": diagnostics["black_litterman"]
            .get("regime", {}).get("posture", "neutral"),
            "note": " ".join(str(notes.get(row.as_of, "")).split()),
            "first": bool(diagnostics.get("is_funding")),
            "returns": {
                "atlas": _clean(row.book_return_net),
                "permanent": _clean(row.permanent_return),
                "spy": _clean(_benchmark_return(
                    diagnostics, trades, previous, gross, benchmark
                )),
            },
        }
        week["headline"] = headline(week, previous_week)
        week["steps"] = explain(week, diagnostics)
        weeks.append(week)
        previous, previous_week = weights, week
    last = history.iloc[-1]
    return weeks, {
        "status": str(last["status"]), "run": str(last["run_utc"])[:10],
        "message": str(last["messages"]),
    }


def _backtest(results_dir: Path) -> dict:
    """Figures and weekly curves of the official backtest."""
    summary = json.loads((results_dir / "summary.json").read_text())
    curves = pd.read_csv(results_dir / "equity_curves.csv", index_col="date")
    windows = [
        {
            "key": key,
            "label": label,
            "start": start,
            "end": end or summary["snapshot_date"],
            "stats": {
                short: {
                    "ret": _clean(m["ann_return"]),
                    "vol": _clean(m["ann_vol"]),
                    "sharpe": _clean(m["excess_sharpe"]),
                    "drop": _clean(m["max_drawdown"]),
                }
                for name, short in _STRATEGIES.items()
                for m in [summary["windows"][key][name]]
            },
        }
        for key, (label, start, end) in _WINDOWS.items()
    ]
    return {
        "until": summary["snapshot_date"],
        "windows": windows,
        "dates": list(curves.index),
        "curves": {
            short: [round(v, 4) for v in curves[short]]
            for short in _STRATEGIES.values()
        },
    }


def collect(
    cfg: dict, live_dir: str | Path | None = None,
    results_dir: str | Path | None = None, built_on: str | None = None,
) -> dict:
    """Everything the page shows, as plain JSON-ready data."""
    live_dir = Path(live_dir) if live_dir else PROJECT_ROOT / "live"
    results_dir = (
        Path(results_dir) if results_dir
        else PROJECT_ROOT / "reports" / "results"
    )
    dash = cfg["dashboard"]
    weeks, last_run = [], None
    for i, version in enumerate(dash["versions"]):
        found, last = _record(version, i, live_dir, cfg)
        weeks += found
        last_run = last or last_run
    return {
        "built": built_on or pd.Timestamp.now(tz="UTC").date().isoformat(),
        "source": dash["source_url"],
        "versions": [
            {k: " ".join(str(v.get(k, "")).split())
             for k in ("name", "started", "summary", "caveat")}
            for v in dash["versions"]
        ],
        "changes": [
            {"date": c["date"], "text": " ".join(c["text"].split())}
            for c in dash["changes"]
        ],
        "names": {
            t: _NAMES.get(t, t) for w in weeks for t in w["weights"]
        },
        "weeks": weeks,
        "last_run": last_run,
        "backtest": _backtest(results_dir),
    }


def render(data: dict, out_path: str | Path) -> Path:
    """Write the page, with `data` embedded as JSON."""
    blob = json.dumps(data, separators=(",", ":"), allow_nan=False)
    blob = blob.replace("<", "\\u003c")
    page = TEMPLATE.read_text(encoding="utf-8")
    if page.count("__DATA__") != 1:
        raise ValueError("The template must hold __DATA__ exactly once.")
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page.replace("__DATA__", blob), encoding="utf-8")
    return out
