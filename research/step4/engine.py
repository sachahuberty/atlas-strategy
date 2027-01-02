"""Evaluates a strategy described by a short list of integers (a genome).

Everything happens in numba on weekly decisions, so hundreds of thousands
of combinations can be tried. `check.py` compares it with the daily
simulator of step 3, itself checked against `atlas.backtest.run`.
"""
from __future__ import annotations

import numpy as np
from numba import njit, prange

import signals as s

GENES = ("uni s1 s2 s3 w2 w3 gate pick k fill wgt g1 g2 gs fb vt lev smooth "
         "core every short").split()
UNI = {
    "all": None,
    "broad": "EQ TECH SMALL INTL EM REIT LTB MTB CORP HY GOLD CMDTY",
    "core": "EQ TECH LTB MTB GOLD CMDTY",
    "core_nocmd": "EQ TECH SMALL LTB MTB GOLD",
    "no_real": "EQ TECH SMALL INTL EM REIT LTB MTB CORP HY TIPS",
    "sectors": "TECH SFIN SENE SHLT SDIS SSTA SMAT SUTL REIT LTB MTB GOLD",
    "sect_only": "TECH SFIN SENE SHLT SDIS SSTA SMAT SUTL REIT",
    "stocks": "EQ TECH SMALL INTL EM REIT SFIN SENE SHLT SDIS SSTA SMAT SUTL",
    "stable": "EQ SHLT SSTA SUTL LTB MTB CORP GOLD",
    "growth": "EQ TECH SHLT SDIS LTB GOLD",
    "two": "EQ TECH",
    "gem": "EQ INTL EM LTB GOLD",
}
UNAMES = list(UNI)
W2 = (0.0, 0.5, 1.0)
K = (1, 2, 3, 4, 6, 9, 30)
WGT = ("equal", "invvol", "erc", "minvar", "maxsharpe", "score", "groups")
VT = (0.0, 0.07, 0.10, 0.13, 0.16)
LEV = (1.0, 1.5, 2.0)
SMOOTH = (0.0, 0.5, 0.8)
CORE = (0.0, 0.3, 0.6)
GS = (1.0, 0.5)
SHORT = (0.0, 0.3, 0.6)
FILL = ("leave", "spread")
PICK = ("global", "by_group")
FB = ("cash", "defensive", "bonds_gold")
ALL = dict(
    uni=UNAMES, s1=s.SIG, s2=s.SIG, s3=s.SIG, w2=W2, w3=W2, gate=["none"] + s.SIG, pick=PICK, k=K, fill=FILL,
    wgt=WGT, g1=s.REG, g2=s.REG, gs=GS, fb=FB, vt=VT, lev=LEV, smooth=SMOOTH, core=CORE, every=(1, 4), short=SHORT)
FIXED = {"EQ": .25, "LTB": .125, "MTB": .125, "GOLD": .125, "CMDTY": .125, "CASH": .25}
COST, SPREAD, SHORT_FEE = 0.001, 0.01, 0.005


def tables(P: s.Panel):
    n = len(P.roles)
    U = np.zeros((len(UNAMES), n), np.bool_)
    for i, u in enumerate(UNAMES):
        names = P.roles if UNI[u] is None else UNI[u].split()
        for c in names:
            if c in P.roles and c not in ("CASH", "STB"):
                U[i, P.roles.index(c)] = True
    grp = np.array([0 if c in s.STOCKS or c == "HY" else 1 if c in ("LTB", "MTB", "STB", "CORP", "TIPS")
                    else 3 if c == "CASH" else 2 for c in P.roles])
    fx = np.zeros((len(P.dates), n))
    for t in range(len(P.dates)):
        for c, v in FIXED.items():
            i = P.roles.index(c) if c in P.roles else -1
            ok = i >= 0 and (P.avail[t, i] or c == "CASH")
            if not ok:
                alt = {"CMDTY": "GOLD", "GOLD": "CMDTY", "LTB": "MTB"}.get(c, "CASH")
                i = P.roles.index(alt) if alt in P.roles and P.avail[t, P.roles.index(alt)] else P.roles.index("CASH")
            fx[t, i] += v
    return U, grp, fx, P.roles.index("CASH"), P.roles.index("EQ")


@njit(cache=True)
def _erc(C, idx, m):
    x = np.ones(m) / m
    for i in range(m):
        x[i] = 1 / np.sqrt(C[idx[i], idx[i]])
    x /= x.sum()
    for _ in range(40):
        for i in range(m):
            a = C[idx[i], idx[i]]
            b = 0.0
            for j in range(m):
                if j != i:
                    b += C[idx[i], idx[j]] * x[j]
            x[i] = (-b + np.sqrt(b * b + 4 * a / m)) / (2 * a)
    return x / x.sum()


@njit(cache=True)
def _mv(C, idx, m, mu):
    """Long-only min variance (mu empty) or max Sharpe, by projected
    multiplicative updates; weights capped at 50% when there are 3+."""
    x = np.ones(m) / m
    for i in range(m):
        x[i] = 1 / C[idx[i], idx[i]]
    x /= x.sum()
    for _ in range(120):
        g = np.zeros(m)
        v = 0.0
        for i in range(m):
            for j in range(m):
                g[i] += C[idx[i], idx[j]] * x[j]
            v += x[i] * g[i]
        if len(mu):
            r = 0.0
            for i in range(m):
                r += mu[i] * x[i]
            if r <= 0:
                return x
            for i in range(m):
                x[i] *= np.exp(min(max(.5 * (mu[i] / r - g[i] / v), -1.0), 1.0))
        else:
            for i in range(m):
                x[i] *= np.exp(min(max(.5 * (1 - g[i] / v), -1.0), 1.0))
        x /= x.sum()
        if m >= 3:
            for i in range(m):
                x[i] = min(x[i], .5)
            x /= x.sum()
    return x


@njit(cache=True)
def weights(g, S, avail, vol, cov, G, F, U, grp, fx, ci):
    """Target weights on every decision date (T x N)."""
    _, T, N = S.shape
    w2, w3 = (0.0, .5, 1.0)[g[4]], (0.0, .5, 1.0)[g[5]]
    kk = (1, 2, 3, 4, 6, 9, 30)[g[8]]
    gs = (1.0, .5)[g[13]]
    vt = (0.0, .07, .10, .13, .16)[g[15]]
    lev = (1.0, 1.5, 2.0)[g[16]]
    sm = (0.0, .5, .8)[g[17]]
    co = (0.0, .3, .6)[g[18]]
    sh = (0.0, .3, .6)[g[20]]
    W = np.zeros((T, N))
    score = np.zeros(N)
    prev = np.zeros(N)
    prev[ci] = 1.0
    idx = np.zeros(N, np.int64)
    empty = np.zeros(0)
    for t in range(T):
        if g[19] == 1 and t % 4 and t > 0:
            W[t] = W[t - 1]
            continue
        # 1. score
        n = 0
        for i in range(N):
            score[i] = -1e9
            if U[g[0], i] and avail[t, i]:
                n += 1
                score[i] = S[g[1], t, i] + w2 * S[g[2], t, i] + w3 * S[g[3], t, i]
        w = np.zeros(N)
        if n == 0:
            w = F[g[14], t].copy()
        else:
            # 2. pick
            m = 0
            order = np.argsort(-score)
            lim = min(kk, n)
            cnt = np.zeros(4, np.int64)
            half = max(1, (lim + 1) // 2)
            for o in range(n):
                i = order[o]
                if m >= lim:
                    break
                if g[7] == 1:
                    a = 0 if grp[i] == 0 else 1
                    if cnt[a] >= half:
                        continue
                    cnt[a] += 1
                if g[6] > 0 and S[g[6] - 1, t, i] <= 0:
                    if g[7] == 1:
                        pass
                    if g[9] == 0:
                        m += 1                       # its slot stays empty
                        idx[m - 1] = -1
                    continue
                m += 1
                idx[m - 1] = i
            slots = m
            m = 0
            for q in range(slots):
                if idx[q] >= 0:
                    idx[m] = idx[q]
                    m += 1
            full = 1.0 if (g[9] == 1 or slots == 0) else m / slots
            if m == 0:
                full = 0.0
            # 3. weight
            if m > 0:
                if g[10] == 0 or m == 1:
                    for q in range(m):
                        w[idx[q]] = 1 / m
                elif g[10] == 1:
                    for q in range(m):
                        w[idx[q]] = 1 / vol[t, idx[q]]
                elif g[10] == 2:
                    x = _erc(cov[t], idx, m)
                    for q in range(m):
                        w[idx[q]] = x[q]
                elif g[10] == 3:
                    x = _mv(cov[t], idx, m, empty)
                    for q in range(m):
                        w[idx[q]] = x[q]
                elif g[10] == 4:
                    mu = np.zeros(m)
                    for q in range(m):
                        mu[q] = max(score[idx[q]], .05) * vol[t, idx[q]]
                    x = _mv(cov[t], idx, m, mu)
                    for q in range(m):
                        w[idx[q]] = x[q]
                elif g[10] == 5:
                    for q in range(m):
                        w[idx[q]] = max(score[idx[q]], .05) / vol[t, idx[q]]
                else:
                    gv = np.zeros(4)
                    for q in range(m):
                        gv[grp[idx[q]]] += 1 / vol[t, idx[q]]
                    for q in range(m):
                        a = grp[idx[q]]
                        w[idx[q]] = 1 / vol[t, idx[q]] / gv[a]
                    # each group scaled to the same risk
                    for a in range(3):
                        if gv[a] > 0:
                            v = 0.0
                            for i in range(N):
                                if grp[i] == a and w[i] > 0:
                                    for j in range(N):
                                        if grp[j] == a and w[j] > 0:
                                            v += w[i] * w[j] * cov[t, i, j]
                            for i in range(N):
                                if grp[i] == a:
                                    w[i] /= np.sqrt(v)
                w *= full / w.sum()
            w += (1 - full) * F[g[14], t]
        # 4. market regime: cut risky assets, money goes to the fallback
        q = G[g[11], t] * G[g[12], t]
        q = 1 - gs * (1 - q)
        if q < 1:
            free = 0.0
            for i in range(N):
                if grp[i] == 0:
                    free += w[i] * (1 - q)
                    w[i] *= q
            w += free * F[g[14], t]
        # 5. extended class: short the weakest assets
        if sh > 0 and n >= 4:
            m = 0
            order = np.argsort(-score)
            for o in range(n - 1, n - 1 - max(1, n // 4), -1):
                i = order[o]
                if score[i] < 0 and S[3, t, i] < 0:
                    idx[m] = i
                    m += 1
            if m:
                tot = 0.0
                for o in range(m):
                    tot += 1 / vol[t, idx[o]]
                for o in range(m):
                    z = sh / vol[t, idx[o]] / tot
                    w[idx[o]] -= z
                    w[ci] += z
        # 6. volatility target
        if vt > 0:
            v = 0.0
            for i in range(N):
                if w[i] != 0 and i != ci:
                    for j in range(N):
                        if w[j] != 0 and j != ci:
                            v += w[i] * w[j] * cov[t, i, j]
            z = min(lev, vt / np.sqrt(v)) if v > 1e-10 else 1.0
            tot = 0.0
            for i in range(N):
                if i != ci:
                    w[i] *= z
                    tot += w[i]
            w[ci] = 1 - tot
            if lev == 1.0 and sh == 0 and w[ci] < 0:
                w /= tot
                w[ci] = 0
        elif lev > 1:
            for i in range(N):
                if i != ci:
                    w[i] *= lev
            w[ci] = 0
            w[ci] = 1 - w.sum()
        # 7. mix with the fixed portfolio, then smooth
        w = co * fx[t] + (1 - co) * w
        w = sm * prev + (1 - sm) * w
        prev = w
        W[t] = w
    return W


@njit(cache=True)
def account(W, fwd, rf, ci, cost):
    """Weekly net returns and turnover; weights drift between decisions."""
    T, N = W.shape
    out = np.zeros(T)
    turn = np.zeros(T)
    h = np.zeros(N)
    h[ci] = 1.0
    for t in range(T):
        c = 0.0
        for i in range(N):
            c += abs(W[t, i] - h[i])
        turn[t] = c / 2
        if turn[t] < .005:
            c = 0.0
            turn[t] = 0.0
            w = h
        else:
            w = W[t]
        r = 0.0
        for i in range(N):
            x = rf[t] if i == ci else fwd[t, i]
            r += w[i] * x
            if w[i] < 0:
                r += w[i] * (.01 if i == ci else .005) / 52
        out[t] = r - cost * turn[t]
        h = np.zeros(N)
        for i in range(N):
            h[i] = w[i] * (1 + (rf[t] if i == ci else fwd[t, i])) / (1 + r)
    return out, turn


@njit(cache=True)
def _stats(x, rf, a, b, out, o):
    m = 0.0
    for t in range(a, b):
        m += x[t] - rf[t]
    m /= b - a
    v = 0.0
    for t in range(a, b):
        v += (x[t] - rf[t] - m) ** 2
    v = np.sqrt(v / (b - a - 1))
    out[o] = m / v * np.sqrt(52) if v > 1e-7 else 0.0
    nav, pk, dd = 1.0, 1.0, 0.0
    for t in range(a, b):
        nav *= 1 + x[t]
        pk = max(pk, nav)
        dd = min(dd, nav / pk - 1)
    out[o + 1] = dd
    out[o + 2] = nav ** (52 / (b - a)) - 1
    out[o + 3] = v * np.sqrt(52)


@njit(parallel=True, cache=True)
def evaluate(genomes, S, avail, vol, cov, G, F, U, grp, fx, ci, fwd, rf, bl, cost):
    """Rows: for each period in `bl` Sharpe, worst drop, return, vol; then
    turnover per year."""
    B = len(bl)
    res = np.zeros((len(genomes), 4 * B + 1))
    for n in prange(len(genomes)):
        W = weights(genomes[n], S, avail, vol, cov, G, F, U, grp, fx, ci)
        x, tu = account(W, fwd, rf, ci, cost)
        for b in range(B):
            _stats(x, rf, bl[b, 0], bl[b, 1], res[n], 4 * b)
        res[n, 4 * B] = tu[bl[0, 0]:bl[0, 1]].mean() * 52
    return res


@njit(parallel=True, cache=True)
def returns(genomes, S, avail, vol, cov, G, F, U, grp, fx, ci, fwd, rf, cost):
    R = np.zeros((len(genomes), len(rf)))
    for n in prange(len(genomes)):
        W = weights(genomes[n], S, avail, vol, cov, G, F, U, grp, fx, ci)
        R[n] = account(W, fwd, rf, ci, cost)[0]
    return R


class Engine:
    def __init__(self, P: s.Panel, periods=None, cost=COST):
        self.P = P
        U, grp, fx, ci, ei = tables(P)
        self.a = (P.S, P.avail, P.vol, P.cov, P.G, P.F, U, grp, fx, ci)
        self.fx, self.ci, self.ei, self.cost = fx, ci, ei, cost
        d = P.dates
        per = periods or [("2008-01-01", "2021-12-31")] + s.BLOCKS
        self.bl = np.array([(np.searchsorted(d, np.datetime64(a)), min(np.searchsorted(d, np.datetime64(b), "right"), len(d) - 1)) for a, b in per])

    def evaluate(self, g):
        return evaluate(np.asarray(g, np.int64), *self.a, self.P.fwd, self.P.rf, self.bl, self.cost)

    def returns(self, g):
        return returns(np.asarray(g, np.int64), *self.a, self.P.fwd, self.P.rf, self.cost)

    def weights(self, g):
        return weights(np.asarray(g, np.int64), *self.a)

    def book(self, W):
        x = account(np.asarray(W, float), self.P.fwd, self.P.rf, self.ci, self.cost)[0]
        out = np.zeros(4 * len(self.bl))
        for b, (i, j) in enumerate(self.bl):
            _stats(x, self.P.rf, i, j, out, 4 * b)
        return x, out

    def benchmarks(self):
        eq = np.zeros_like(self.fx)
        eq[:, self.ei] = 1.0
        return {"S&P 500": self.book(eq)[1], "fixed mix": self.book(self.fx)[1]}


def sample(n, rng, extended=False, **fixed):
    """Random strategies. Duplicate or meaningless genes are neutralised so
    that two different rows are two different strategies."""
    g = np.zeros((n, len(GENES)), np.int64)
    for j, k in enumerate(GENES):
        g[:, j] = rng.integers(0, len(ALL[k]), n)
    p = {k: j for j, k in enumerate(GENES)}
    # half the strategies carry no volatility target, most use one regime
    g[rng.random(n) < .5, p["vt"]] = 0
    g[rng.random(n) < .4, p["g2"]] = 0
    g[rng.random(n) < .15, p["g1"]] = 0
    g[rng.random(n) < .3, p["gate"]] = 0
    for k, v in fixed.items():
        g[:, p[k]] = v if np.ndim(v) == 0 else rng.choice(v, n)
    if not extended:
        g[:, p["lev"]] = 0
        g[:, p["short"]] = 0
    return canon(g)


def canon(g):
    p = {k: j for j, k in enumerate(GENES)}
    g = g.copy()
    g[g[:, p["w2"]] == 0, p["s2"]] = 0
    g[g[:, p["w3"]] == 0, p["s3"]] = 0
    g[g[:, p["gate"]] == 0, p["fill"]] = 0
    a, b = g[:, p["g1"]].copy(), g[:, p["g2"]].copy()
    g[:, p["g1"]], g[:, p["g2"]] = np.maximum(a, b), np.minimum(a, b)
    g[a == b, p["g2"]] = 0
    g[g[:, p["g1"]] == 0, p["gs"]] = 0
    return np.unique(g, axis=0)


def describe(g) -> str:
    v = {k: ALL[k][i] for k, i in zip(GENES, g)}
    sc = v["s1"] + "".join(f" + {v['w' + q]}x{v['s' + q]}" for q in "23" if v["w" + q])
    t = [f"{v['uni']}: {sc}", f"gate {v['gate']}/{v['fill']}" if v["gate"] != "none" else "",
         f"top {v['k']} {v['pick']}", v["wgt"],
         f"regime {v['g1']}" + (f"*{v['g2']}" if v["g2"] != "none" else "") + f" x{v['gs']}" if v["g1"] != "none" else "",
         f"fallback {v['fb']}", f"vol {v['vt']}" if v["vt"] else "", f"lev {v['lev']}" if v["lev"] > 1 else "",
         f"short {v['short']}" if v["short"] else "", f"smooth {v['smooth']}" if v["smooth"] else "",
         f"core {v['core']}" if v["core"] else "", "monthly" if v["every"] == 4 else ""]
    return " | ".join(x for x in t if x)


@njit(parallel=True, cache=True)
def mean_weights(genomes, mult, S, avail, vol, cov, G, F, U, grp, fx, ci):
    """Average target weights of many strategies."""
    parts = np.zeros((16, S.shape[1], S.shape[2]))
    for k in prange(16):
        for n in range(k, len(genomes), 16):
            parts[k] += mult[n] * weights(genomes[n], S, avail, vol, cov, G, F, U, grp, fx, ci)
    return parts.sum(axis=0) / mult.sum()
