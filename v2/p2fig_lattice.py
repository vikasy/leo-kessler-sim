import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
res = json.load(open("results/lattice.json")); T = res["meta"]["T"]; n = len(res["U"]["curve"]); tt = np.arange(n) * 12 * T / 86400
fig, ax = plt.subplots(figsize=(5.4, 3.5), dpi=200)
ax.semilogy(tt, np.maximum(res["U"]["curve"], 1e-2), color="#999999", lw=4.0, alpha=0.6, label="no control")
for arch, c, lab in (("C", "#d95f02", "neighbour sends its planned thrust; no measurement"), ("S", "#1f77b4", "neighbour sends its navigation state (needs satellite navigation)"), ("O", "#1b9e77", "planned thrust + own link ranging (observer)")):
    ax.semilogy(tt, np.maximum(res[arch]["curve"], 1e-2), color=c, lw=1.5, label=lab)
ax.axhline(1e3, color="k", lw=0.6, ls=":"); ax.text(59.5, 1.25e3, "1 km", ha="right", fontsize=7)
ax.set_xlabel("days"); ax.set_ylabel("rms error in spacing between neighbours (m)"); ax.set_ylim(1e-2, 1e7); ax.set_xlim(0, 60)
ax.legend(frameon=False, fontsize=6.8, loc="center right", bbox_to_anchor=(1.0, 0.42)); ax.spines[["top", "right"]].set_visible(False); ax.grid(alpha=0.2, lw=0.4)
fig.tight_layout(); fig.savefig("figs/p2_fig5.png")
