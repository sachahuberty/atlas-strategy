"""The last test. final.py build   -> panels and forecasts (no result shown)
                 final.py check   -> plumbing only: shapes, sums, gaps
                 final.py open    -> results, once"""
from __future__ import annotations

import json
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import candidates as c
import engine as en
import finalists as f
import looptest as lt
import ml
import signals as s
from datasets import DS, load  # noqa: F401
from panels import add_ml_regime

warnings.filterwarnings("ignore")
D = f.D
WIN = {"us": ("2022-01-01", "2026-12-30"), "europe": ("2014-01-01", "2026-12-30"),
       "japan": ("2014-01-01", "2026-12-30"), "china": ("2018-01-01", "2026-12-30")}


def build():
    t0 = time.time()
    us = ml.table(load("us", True))
    jobs = []
    for m in WIN:
        ds = load(m, True)
        app = None if m == "us" else ml.table(ds).assign(y=np.nan)[us.columns]
        for k, j in ml.CHOSEN.items():
            jobs.append((m, k, (k, j, us, 2012, 2026, app)))
    fc = {m: {} for m in WIN}
    with ProcessPoolExecutor(4) as ex:
        for (m, k, _), r in zip(jobs, ex.map(ml.walk, [a for *_, a in jobs])):
            fc[m][k] = ml.wide(r[2])
    for m in WIN:
        x = fc[m]
        x["avg"] = sum(v.fillna(0) for v in x.values()) / len(x) * 1.3
        P = add_ml_regime(s.make_panel(load(m, True), True, x, "2012-01-01"))
        pd.to_pickle(P, f"{D}P_final_{m}.pkl")
        print(m, P.S.shape, round(time.time() - t0), flush=True)


def markets():
    return {m: lt.Market(pd.read_pickle(f"{D}P_final_{m}.pkl"), load(m, True), *WIN[m]) for m in WIN}


def check():
    S = f.all_strategies()
    for m, M in markets().items():
        print(m, M.P.dates[[0, -1]].date, "days", len(M.idx), "missing signals", np.isnan(M.P.S).sum(), "missing index days", int((M.idx == 0).sum()))
        for n in f.FINAL:
            W = S[n][1](M.P)
            k = W.loc[WIN[m][0]:]
            assert not W.isna().any().any(), n
            assert abs(W.sum(axis=1) - 1).max() < 1e-6, n
            print(f"   {n}: rows {len(k)}, lowest weight {k.drop(columns='CASH').min().min():.2f}, most invested {1 - k.CASH.min():.2f}")


def passes(r):
    """The rule of the protocol, on the four markets."""
    a = sum(x["sharpe"] > x["idx"] for x in r.values())
    b = sum(x["sharpe"] > x["mix"] for x in r.values())
    return a, b, min(x["mdd"] for x in r.values()), a >= 3 and b >= 3 and min(x["mdd"] for x in r.values()) >= -.25


def one(M, W, p=True):
    x = M.run(W)
    turn = M.turn
    a, i, b = M.st(x), M.st(M.idx), M.st(M.mix)
    h = M.st(M.run(W, .003, 1))
    d = dict(**a, idx=i["sharpe"], idx_ret=i["ret"], idx_mdd=i["mdd"], mix=b["sharpe"], mix_ret=b["ret"], mix_mdd=b["mdd"], hard=h["sharpe"], turn=turn)
    if p:
        d["p"] = lt.pvalue(x, M.idx, M.rf)
        d["p_mix"] = lt.pvalue(x, M.mix, M.rf)
    return d, x


def open_():
    S = f.all_strategies()
    Ms = markets()
    res, cur = {}, {}
    for n in f.FINAL:
        res[n] = {}
        for m, M in Ms.items():
            res[n][m], x = one(M, S[n][1](M.P))
            cur[n, m] = x
    for m, M in Ms.items():
        cur["index", m], cur["fixed mix", m] = M.idx, M.mix
    pd.to_pickle(cur, D + "final_curves.pkl")
    json.dump(res, open(D + "final.json", "w"), indent=1)
    for n, r in res.items():
        a, b, dd, ok = passes(r)
        print(f"\n{n}: {'PASSES' if ok else 'fails'} (beats index {a}/4, mix {b}/4, worst drop {dd:.3f})")
        for m, x in r.items():
            print("   %-7s Sharpe %.2f (index %.2f, mix %.2f) return %.3f (%.3f, %.3f) drop %.3f (%.3f, %.3f) vol %.3f costs x3 + delay %.2f p %.2f" % (
                m, x["sharpe"], x["idx"], x["mix"], x["ret"], x["idx_ret"], x["mix_ret"], x["mdd"], x["idx_mdd"], x["mix_mdd"], x["vol"], x["hard"], x["p"]))


def placebo():
    """The same rule for strategies drawn at random."""
    rng = np.random.default_rng(4242)
    Ms = markets()
    for ext in (False, True):
        g = en.sample(3000, rng, ext)
        g = g[rng.permutation(len(g))]
        for lab, sets in (("random single strategies", [g[[i]] for i in range(200)]),
                          ("averages of 40 random strategies", [g[rng.choice(len(g), 40, False)] for _ in range(40)]),
                          ("averages of 1000 random strategies", [g[rng.choice(len(g), 1000, False)] for _ in range(3)])):
            ok, sh = [], []
            for q in sets:
                r = {m: one(M, c.committee(M.P, q), False)[0] for m, M in Ms.items()}
                ok.append(passes(r)[3])
                sh.append([x["sharpe"] for x in r.values()])
            print("extended" if ext else "plain", lab, len(sets), "pass %.0f%%" % (100 * np.mean(ok)), dict(zip(Ms, np.median(sh, 0).round(2))), flush=True)


if __name__ == "__main__":
    os.environ.setdefault("ATLAS_STEP4_FINAL", "0")
    {"build": build, "check": check, "open": open_, "placebo": placebo}[sys.argv[1]]()
