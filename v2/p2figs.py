import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from analyze import load
C = dict(blue="#0072B2", orange="#D55E00", green="#009E73", grey="#666666")
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6", "savefig.dpi": 200})
g = {r["seed"]: r for r in load("gov_both_N150000")}; u = {r["seed"]: r for r in load("scan550_N150000")}; h = {r["seed"]: r for r in load("gov_hold_N150000")}
s = 0
f, ax = plt.subplots(2, 1, figsize=(6.4, 4.4), sharex=True, gridspec_kw=dict(height_ratios=[2.2, 1]))
def ser(r):
    y = np.array(r["Y"]["NA"]); idx = np.nonzero(y)[0]; return idx + 0.5, y[idx] / 1e3
x, y = ser(u[s]); ax[0].plot(x, y, color=C["orange"], label="no governor"); ax[0].plot(x[-1], y[-1], "x", color=C["orange"], ms=8, mew=2)
x, y = ser(h[s]); ax[0].plot(x, y, color=C["grey"], ls="--", label="governor: launch hold only")
x, y = ser(g[s]); ax[0].plot(x, y, color=C["blue"], label="governor: protective attitude and launch hold")
ax[0].set_ylabel("working satellites (thousands)"); ax[0].legend(frameon=False, fontsize=7.5, loc="lower right"); ax[0].set_ylim(0, 160)
fy = np.array(g[s]["Y"]["f107"]); idx = np.nonzero(fy)[0]; ax[1].plot(idx + 0.5, fy[idx], color=C["green"]); ax[1].set_ylabel("F10.7 (sfu)"); ax[1].set_xlabel("year of run")
f.tight_layout(); f.savefig("figs/p2_fig3.png"); print("ok", u[s]["runaway"])
