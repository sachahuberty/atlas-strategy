"""One panel per surviving strategy: risk-adjusted return in the five
periods and markets it had never seen."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = "/home/user/s4/"
R = json.load(open(D + "final.json"))
L = {x["name"]: x for x in json.load(open(D + "register.json"))}
S = [("published mix_of_4", "Mélange de 4 stratégies publiées"),
     ("nothing chosen: crowd + ML + published + online", "Grand mélange avec machine learning"),
     ("committee short", "Comité de 40 avec vente à découvert")]
M = [("europe", "Europe 2014-2026"), ("japan", "Japon 2014-2026"), ("china", "Chine 2018-2026"), ("us", "États-Unis 2022-2026")]
INK, SUB, GRID, ORANGE, BLUE, GREY = "#191919", "#666666", "#e6e6e6", "#f47230", "#257de0", "#9c9c9c"
plt.rcParams["font.family"] = ["Inter", "DejaVu Sans"]
fig, ax = plt.subplots(1, 3, figsize=(13, 5.1), sharex=True, sharey=True, dpi=200)
rows = ["États-Unis 1973-2006"] + [b for _, b in M]
for a, (k, title) in zip(ax, S):
    v = [(L[k]["sharpe"], L[k]["idx"], L[k]["mix"])] + [(R[k][m]["sharpe"], R[k][m]["idx"], R[k][m]["mix"]) for m, _ in M]
    for i, (s, x, f) in enumerate(v):
        y = len(v) - 1 - i
        a.plot([min(s, x, f), max(s, x, f)], [y, y], color=GRID, lw=3, zorder=1, solid_capstyle="round")
        a.scatter(f, y, s=75, color=BLUE, zorder=2, edgecolor="white", lw=1.6)
        a.scatter(x, y, s=75, color=GREY, zorder=3, edgecolor="white", lw=1.6)
        a.scatter(s, y, s=125, color=ORANGE, zorder=4, edgecolor="white", lw=1.6)
        a.text(s, y + .2, f"{s:.2f}".replace(".", ","), ha="center", va="bottom", fontsize=10.5, color=INK, fontweight="semibold")
    a.set_title(title, loc="left", fontsize=12, color=INK, fontweight="semibold", pad=12)
    a.set_yticks(range(len(v)), rows[::-1], fontsize=10.5, color=INK)
    a.set_ylim(-.5, 4.6)
    a.set_xlim(-.05, 1.05)
    a.set_xticks([0, .25, .5, .75, 1], ["0", "0,25", "0,5", "0,75", "1"], color=SUB, fontsize=9.5)
    a.grid(axis="x", color=GRID, lw=.8)
    a.set_axisbelow(True)
    a.tick_params(length=0)
    for q in a.spines.values():
        q.set_visible(False)
ax[1].set_xlabel("Ratio de Sharpe (rendement au-dessus du cash, par unité de risque)", color=SUB, fontsize=10)
h = [plt.Line2D([], [], marker="o", ls="", ms=m, color=c, label=t) for c, m, t in
     ((ORANGE, 10, "La stratégie"), (GREY, 8, "L'indice local"), (BLUE, 8, "Un mélange fixe (actions, obligations, matières premières, cash)"))]
fig.legend(handles=h, loc="upper left", bbox_to_anchor=(.012, .905), ncol=3, frameon=False, fontsize=10, labelcolor=INK, handletextpad=.3)
fig.suptitle("À risque égal, les 3 survivantes battent l'indice partout, sauf aux États-Unis depuis 2022", x=.018, y=.975, ha="left", fontsize=15, color=INK, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, .87), w_pad=2)
fig.savefig("/mnt/project-files/step4/strategies_survivantes.png", facecolor="white")
