"""The dashboard only restates recorded decisions, so these tests check
that its numbers and sentences match the records."""

import json
import re

import pandas as pd
import pytest

from atlas import dashboard, data

CLASSES = {"SPY": "equity", "AGG": "fixed_income", "GLD": "commodity",
           "BIL": "cash"}


def _diagnostics(**changes):
    diag = {
        "is_funding": False,
        "class_bucket": CLASSES,
        "black_litterman": {
            "regime": {
                "posture": "risk_off", "current_state": 1,
                "state_profiles": {"1": {"mean_return": -0.09, "vol": 0.27}},
            },
            "gate": {"selected": "gmv"},
            "candidate_books": {
                "gmv": {"weights": {"SPY": 0.1, "AGG": 0.6, "BIL": 0.3}}
            },
        },
        "anomaly": {"fired": False, "recon_error": 0.52, "threshold": 5.3},
        "turnover": {"wanted_one_way": 0.453, "executed_one_way": 0.02,
                     "cap": 0.02, "cap_binding": True, "skipped": False},
        "overlays": {"trend_filter": {
            "lookback_days": 210, "moved_to_cash": 0.3,
            "sold": {"SPY": 0.2, "GLD": 0.1, "AGG": 0.0001},
        }},
        "performance": {},
    }
    diag.update(changes)
    return diag


def _week(weights, posture="risk_off"):
    return {"weights": weights, "classes": CLASSES, "posture": posture}


def _text(steps, question):
    return next(s for s in steps if s["q"].startswith(question))


def test_headline_follows_cash_and_posture():
    calm = {"SPY": 0.5, "AGG": 0.3, "GLD": 0.1, "BIL": 0.1}
    assert dashboard.headline(
        _week({"SPY": 0.3, "AGG": 0.1, "GLD": 0.14, "BIL": 0.46}), None
    ) == "Atlas keeps 46% in cash"
    assert dashboard.headline(
        _week(calm), _week(calm, "risk_on")
    ) == "Atlas turns cautious, with 50% in stocks"
    assert dashboard.headline(
        _week(calm, "risk_on"), _week(calm, "risk_on")
    ) == "Atlas stays confident, with 50% in stocks"


def test_explain_states_the_recorded_facts():
    steps = dashboard.explain(_week({}), _diagnostics())
    assert "\u22129% a year" in _text(steps, "How does")["text"]
    assert _text(steps, "Which")["mark"] == "Lowest risk"
    assert "10% stocks, 60% bonds and 30% cash" in _text(steps, "Which")["text"]
    trend = _text(steps, "Is anything falling")
    assert trend["text"].startswith("SPY and GLD are below their 210-day")
    assert trend["mark"] == "30% to cash"
    trade = _text(steps, "How much")
    assert trade["mark"] == "2.0%" and "45.3%" in trade["text"]


def test_explain_covers_an_alarm_and_a_record_without_the_filter():
    diag = _diagnostics(
        overlays={}, anomaly={"fired": True, "recon_error": 6, "threshold": 5}
    )
    steps = dashboard.explain({**_week({}), "note": "It was false."}, diag)
    assert _text(steps, "Is anything unusual")["mark"] == "Alarm"
    assert _text(steps, "Is anything unusual")["text"].endswith("It was false.")
    assert _text(steps, "Is anything falling")["mark"] == "Not used yet"


def test_benchmark_return_is_recovered_from_the_drift():
    # SPY +5%, the rest flat: the book gains 2%, SPY drifts up in weight.
    before = pd.Series({"SPY": 0.4, "BIL": 0.6})
    after = before * [1.05, 1.0] / 1.02
    trades = pd.DataFrame({"current": after})
    assert dashboard._benchmark_return(
        _diagnostics(), trades, before, 0.02, "SPY"
    ) == pytest.approx(0.05)
    recorded = _diagnostics(performance={"benchmark_return": 0.01})
    assert dashboard._benchmark_return(
        recorded, trades, before, 0.02, "SPY"
    ) == 0.01
    none_held = pd.Series({"SPY": 0.0, "BIL": 1.0})
    assert dashboard._benchmark_return(
        _diagnostics(), trades, none_held, 0.02, "SPY"
    ) is None


def test_page_holds_the_first_live_record(tmp_path):
    """End to end on the archived record shipped with the repository."""
    results = tmp_path / "results"
    results.mkdir()
    src = data.PROJECT_ROOT / "reports" / "results" / "summary.json"
    (results / "summary.json").write_text(src.read_text())
    pd.DataFrame(
        {c: [1.0, 1.1] for c in ("atlas", "permanent", "spy")},
        index=pd.Index(["2013-12-31", "2014-01-03"], name="date"),
    ).to_csv(results / "equity_curves.csv")

    content = dashboard.collect(
        data.load_config(), results_dir=results, built_on="2027-01-01"
    )
    first = [w for w in content["weeks"] if w["version"] == 0]
    assert len(first) == 10
    record = data.PROJECT_ROOT / "live" / "archive" / "pre_trend_filter"
    history = pd.read_csv(record / "history.csv")
    net = history.loc[history["status"] == "ok", "book_return_net"]
    assert [w["returns"]["atlas"] for w in first[1:]] == pytest.approx(
        net.iloc[1:].round(6).tolist()
    )
    for week in first:
        assert sum(week["weights"].values()) == pytest.approx(1, abs=1e-3)
        assert len(week["steps"]) == 5

    page = dashboard.render(content, tmp_path / "out" / "index.html")
    html = page.read_text(encoding="utf-8")
    blob = re.search(
        r'<script type="application/json" id="data">(.*?)</script>', html, re.S
    ).group(1)
    assert json.loads(blob)["weeks"][-1]["date"] == content["weeks"][-1]["date"]


def test_render_keeps_recorded_text_out_of_the_markup(tmp_path):
    page = dashboard.render({"x": "</script><b>"}, tmp_path / "p.html")
    assert "</script><b>" not in page.read_text(encoding="utf-8")
