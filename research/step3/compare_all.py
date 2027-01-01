"""All strategies on one yardstick (lib.stats): finalists, current Atlas,
repo benchmarks. Paired block bootstrap of the Sharpe gap."""
import numpy as np, pandas as pd, lib, blocks as B
c = B.Ctx(allow_test=True); rf = c.rf
assert rf.index[-1] >= pd.Timestamp("2026-10-22") and rf.notna().all(), "run with ATLAS_STEP3_TEST=1"
D = pd.read_pickle("/home/user/research/final_test_daily.pkl").drop(columns="Permanent")
D["Current Atlas"] = pd.read_pickle("/tmp/bt/new2_full.pkl")[0]["atlas"].daily_returns
b = pd.read_pickle("/tmp/bt/newbench_full.pkl")[0]
for k in ("permanent", "sixty_forty"): D["Bench " + k] = b[k].daily_returns
spy_gap = (D["SPY"] - b["spy"].daily_returns).abs().loc["2011-02":].max()
print("SPY here vs repo engine, max daily gap", spy_gap)
def boot(x, y, n=4000, L=21, seed=0):
    e = np.c_[x - rf.reindex(x.index), y - rf.reindex(y.index)]; T = len(e); g = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        i = (g.integers(0, T, T // L + 1)[:, None] + np.arange(L)).ravel()[:T] % T
        q = e[i]; s = q.mean(0) / q.std(0) * 252 ** .5; out.append(s[0] - s[1])
    return np.percentile(out, [5, 95]), float(np.mean(np.array(out) > 0))
for a, z in (("2022-01-01", "2026-10-22"), ("2014-01-01", "2021-12-31"), ("2014-01-01", "2026-10-22"), ("2011-01-03", "2026-10-22")):
    t = pd.DataFrame({k: lib.stats(D[k].dropna(), rf, a, z) for k in D}).T
    if a != "2011-01-03":
        for ref in ("Current Atlas", "SPY"):
            t["P(Sharpe>" + ref + ")"] = [np.nan if k == ref else boot(D[k].loc[a:z], D[ref].loc[a:z], 800)[1] for k in t.index]
    print(f"\n{a} -> {z}\n" + t.round(3).to_string())
    t.to_csv(f"/home/user/research/compare_{a[:4]}_{z[:4]}.csv")
D.to_pickle("/home/user/research/compare_daily.pkl")
