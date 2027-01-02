"""Daily strategies from Chan's book, grid-searched on the training years:
pairs (rolling regression and Kalman filter), linear long-short reversal,
Bollinger and RSI dips on the index, turn of the month."""
import itertools
import time
import warnings

import numpy as np
import pandas as pd
from numba import njit

import signals as s
from datasets import DS, load  # noqa: F401

warnings.filterwarnings("ignore")
ds = load()
T0 = time.time()
BL = s.BLOCKS


def report(name, rets: dict):
    """`rets`: setting -> daily excess returns after costs."""
    R = pd.DataFrame(rets)["2008":"2021"]
    f = lambda x: x.mean() / (x.std() + 1e-12) * 252 ** .5
    B = pd.concat([f(R[a:b]) for a, b in BL], axis=1)
    sc = B.mean(axis=1) - .5 * B.std(axis=1, ddof=0)
    o = sc.sort_values(ascending=False)
    # nested: chosen on three blocks, judged on the fourth
    nest = []
    for h in range(4):
        k = [i for i in range(4) if i != h]
        q = B[k].mean(axis=1) - .5 * B[k].std(axis=1, ddof=0)
        nest.append(B[h][q.idxmax()])
    print(f"{name}: {len(R.columns)} settings, best training Sharpe {f(R)[o.index[0]]:.2f} {o.index[0]}, "
          f"median {f(R).median():.2f}, chosen on 3 blocks and judged on the 4th {np.mean(nest):.2f}  ({time.time() - T0:.0f}s)", flush=True)
    return R[o.index[0]]


@njit(cache=True)
def pair(x, y, look, zi, zo, cost, kal, delta):
    """Spread y - beta x. Positions sized to one unit of gross exposure."""
    T = len(x)
    out = np.zeros(T)
    pos = 0
    b0 = b1 = 0.0
    P00 = P11 = 1.0
    P01 = 0.0
    wy = wx = 0.0
    e_hist = np.zeros(T)
    for t in range(1, T):
        out[t] = wy * (np.exp(y[t] - y[t - 1]) - 1) + wx * (np.exp(x[t] - x[t - 1]) - 1)
        if t < look:
            continue
        if kal:
            P00 += delta; P11 += delta
            e = y[t] - b0 - b1 * x[t]
            Q = P00 + 2 * x[t] * P01 + x[t] * x[t] * P11 + 1e-3
            k0, k1 = (P00 + x[t] * P01) / Q, (P01 + x[t] * P11) / Q
            b0 += k0 * e; b1 += k1 * e
            a00, a01, a11 = P00, P01, P11
            P00 = a00 - k0 * (a00 + x[t] * a01)
            P01 = a01 - k0 * (a01 + x[t] * a11)
            P11 = a11 - k1 * (a01 + x[t] * a11)
            z, beta = e / np.sqrt(Q), b1
            e_hist[t] = e
            if t > 2 * look:
                sd = e_hist[t - look:t].std()
                z = e / sd if sd > 0 else 0.0
            else:
                z = 0.0
        else:
            xs, ys = x[t - look + 1:t + 1], y[t - look + 1:t + 1]
            mx, my = xs.mean(), ys.mean()
            beta = ((xs - mx) * (ys - my)).sum() / (((xs - mx) ** 2).sum() + 1e-12)
            r = ys - my - beta * (xs - mx)
            z = r[-1] / (r.std() + 1e-12)
        beta = min(max(beta, .2), 3.0)
        new = pos
        if pos == 0:
            new = -1 if z > zi else 1 if z < -zi else 0
        elif (pos == 1 and z > -zo) or (pos == -1 and z < zo):
            new = 0
        if new != pos:
            g = 1 + beta
            a, b = new / g, -new * beta / g
            out[t] -= cost * (abs(a - wy) + abs(b - wx)) / 2
            wy, wx, pos = a, b, new
    return out


def pairs():
    """Each year, trade the 10 most correlated pairs of the past two years."""
    c = [k for k in s.STOCKS + ["LTB", "MTB", "CORP", "HY", "GOLD", "CMDTY", "TIPS"] if k in ds.r]
    r = ds.r["2006":][c].fillna(0)
    lp = np.log(1 + r).cumsum()
    sel = {}
    for y in range(2008, 2022):
        q = r[f"{y - 2}":f"{y - 1}"].corr()
        v = [(q.iloc[i, j], c[i], c[j]) for i in range(len(c)) for j in range(i)]
        sel[y] = [(a, b) for _, a, b in sorted(v, reverse=True)[:10]]
    out = {}
    use = sorted({p for v in sel.values() for p in v})
    for kal, look, zi, zo, de in itertools.product((False, True), (20, 60, 120, 250), (1.0, 1.5, 2.0, 2.5), (0.0, .5), (1e-6, 1e-4)):
        if not kal and de != 1e-6:
            continue
        P = pd.DataFrame({p: pair(lp[p[1]].to_numpy(), lp[p[0]].to_numpy(), look, zi, zo, .001, kal, de) for p in use}, r.index)
        x = pd.concat([P.loc[str(y), v].mean(axis=1) for y, v in sel.items()])
        out["kalman" if kal else "rolling", look, zi, zo, de] = x
    return report("pairs", out)


def reversal():
    c = [k for k in s.STOCKS if k in ds.r]
    r = ds.r["2006":][c].fillna(0)
    out = {}
    for look, hold, sign in itertools.product((1, 2, 5, 10, 21), (1, 5, 10, 21), (1, -1)):
        x = r.rolling(look).sum()
        w = -sign * x.sub(x.mean(axis=1), axis=0)
        w = w.div(w.abs().sum(axis=1) + 1e-12, axis=0).rolling(hold).mean()
        tu = w.diff().abs().sum(axis=1) / 2
        out["reversal" if sign > 0 else "momentum", look, hold] = (w.shift(1) * r).sum(axis=1) - .001 * tu.shift(1).fillna(0)
    return report("linear long-short", out)


def dips():
    r, rf = ds.r["EQ"]["2005":], ds.rf["2005":]
    p = (1 + r).cumprod()
    up = (p > p.rolling(200).mean())
    out = {}
    d = p.diff()
    for n, lo, hi, tr in itertools.product((2, 3, 5, 14), (10, 20, 30), (50, 60, 70), (True, False)):
        rsi = 100 - 100 / (1 + d.clip(lower=0).ewm(alpha=1 / n).mean() / (-d.clip(upper=0)).ewm(alpha=1 / n).mean())
        s0 = pd.Series(np.where((rsi < lo) & (up if tr else True), 1.0, np.where(rsi > hi, 0.0, np.nan)), p.index).ffill().fillna(0)
        out["rsi", n, lo, hi, tr] = s0.shift(1) * (r - rf) - .001 * s0.diff().abs().shift(1)
    for n, k, tr in itertools.product((10, 20, 50), (1, 1.5, 2), (True, False)):
        z = (p - p.rolling(n).mean()) / p.rolling(n).std()
        s0 = pd.Series(np.where((z < -k) & (up if tr else True), 1.0, np.where(z > 0, 0.0, np.nan)), p.index).ffill().fillna(0)
        out["bollinger", n, k, tr] = s0.shift(1) * (r - rf) - .001 * s0.diff().abs().shift(1)
    return report("dips on the index", out)


def calendar():
    r, rf = ds.r["EQ"]["2005":], ds.rf["2005":]
    k = pd.Series(r.index, r.index).groupby([r.index.year, r.index.month])
    first, last = k.cumcount() + 1, k.cumcount(ascending=False) + 1
    p = (1 + r).cumprod()
    up = (p > p.rolling(200).mean()).shift(1).fillna(False)
    out = {}
    for a, b, tr in itertools.product((0, 1, 2, 3, 4, 5), (1, 2, 3, 4, 5), ("only", "or trend", "and trend")):
        on = ((first <= b) | (last <= a)).astype(float)
        if tr == "or trend":
            on = np.maximum(on, up.astype(float))
        elif tr == "and trend":
            on = on * up
        out[a, b, tr] = on * (r - rf) - .001 * on.diff().abs()
    return report("turn of the month", out)


if __name__ == "__main__":
    e = (ds.r["EQ"] - ds.rf)["2008":"2021"]
    print("S&P 500 %.2f" % (e.mean() / e.std() * 252 ** .5))
    best = {"linear": reversal(), "dips": dips(), "calendar": calendar(), "pairs": pairs()}
    pd.DataFrame(best).to_pickle("/home/user/s4/book_best.pkl")
