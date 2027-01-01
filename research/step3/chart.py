import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.dates as md, pandas as pd
D = pd.read_pickle("/home/user/research/compare_daily.pkl")
S = [("SPY", "S&P 500", "#00b894"), ("Current Atlas", "Atlas actuel", "#f47230"), ("1 Mix of four (recommended)", "Nouveau mélange", "#257de0")]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": "#191919", "axes.labelcolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666"})
fig, ax = plt.subplots(1, 2, figsize=(11, 5), dpi=200, gridspec_kw={"width_ratios": [1, 1], "wspace": .45})
P = [("2014-01-01", "2021-12-31", "2014-2021 : années utilisées pour choisir"), ("2022-01-01", "2026-10-22", "2022-2026 : le test")]
for x, (a, z, t) in zip(ax, P):
    ends = []
    for k, n, col in S:
        v = (1 + D[k].loc[a:z]).cumprod() * 100; x.plot(v.index, v, color=col, lw=2, solid_capstyle="round", label=n); ends.append([v.iloc[-1], v.iloc[-1], n, col, v.index[-1]])
    ends.sort(); lo, hi = x.get_ylim(); gap = (hi - lo) * .09
    for i in range(1, len(ends)): ends[i][0] = max(ends[i][0], ends[i - 1][0] + gap)
    for y, v, n, col, dt in ends:
        x.plot([dt], [v], "o", ms=6, color=col, mec="white", mew=1.5, clip_on=False, zorder=5)
        x.annotate(f"{n}\n{v:.0f}", (1.03, y), xycoords=("axes fraction", "data"), va="center", color="#191919")
    x.set_title(t, loc="left", fontsize=11, fontweight="bold", color="#191919", pad=10)
    x.grid(axis="y", color="#e6e6e6", lw=.8); x.set_axisbelow(True)
    for s in ("top", "right", "left"): x.spines[s].set_visible(False)
    x.spines["bottom"].set_color("#cccccc"); x.tick_params(length=0); x.set_xlim(pd.Timestamp(a), D.loc[a:z].index[-1])
    x.xaxis.set_major_locator(md.YearLocator(2 if a < "2020" else 1)); x.xaxis.set_major_formatter(md.DateFormatter("%Y"))
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper left", bbox_to_anchor=(.055, .905), ncol=3, frameon=False)
fig.text(.06, .945, "Le nouveau mélange battait l'Atlas actuel avant 2022, mais pas pendant le test", fontsize=14, fontweight="bold")
fig.text(.06, .015, "Valeur de 100 investis au début de chaque période, frais inclus pour les stratégies. Échelles verticales différentes.", color="#666666", fontsize=9)
fig.subplots_adjust(top=.77, bottom=.11, left=.06, right=.865)
fig.savefig("/mnt/project-files/step3/test_2022_2026.png", facecolor="white")
