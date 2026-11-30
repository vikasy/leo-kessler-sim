import json, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, kessler_sim2 as ks
from analyze import load
S = json.load(open("results/summary.json")); V = json.load(open("results/validate.json"))
C = dict(blue="#0072B2", orange="#D55E00", green="#009E73", grey="#666666", purple="#7B4EA3", sky="#56B4E9", yellow="#B8860B")
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "lines.linewidth": 1.6, "savefig.dpi": 200})
def save(f, n): f.tight_layout(); f.savefig(f"figs/{n}.png"); plt.close(f)

# Fig 1: kernel + atmosphere
f, ax = plt.subplots(1, 3, figsize=(9.6, 3.0))
inc = np.arange(1, 180, 2); K = ks._KHAT
ax[0].plot(inc, np.diag(K), color=C["blue"], label="same inclination")
ax[0].plot(inc, K[int(97.7 / 2)], color=C["orange"], label="vs 97.7° (SSO)")
ax[0].plot(inc, K[int(53 / 2)], color=C["green"], label="vs 53°")
ax[0].axhline(8 / 0.8 / 7.59, color=C["grey"], ls="--", lw=1, label="uniform density, 8 km/s (1.32)")

ax[0].set_ylim(0.5, 3.2); ax[0].set_xlim(10, 170); ax[0].set_xlabel("inclination (deg)"); ax[0].set_ylabel("kernel K̂ (units of circular speed)"); ax[0].legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.95, fontsize=7, loc="upper left"); ax[0].set_title("(a) collision kernel", fontsize=9)
A = ks._ATM; cols = [C["sky"], C["blue"], C["green"], C["orange"]]
for j, c in zip((0, 3, 5, 7), cols):
    ax[1].semilogy(A["alt_km"], A["rho"][j], color=c, label=f"F10.7 = {A['F'][j]:.0f}")
ax[1].semilogy([0, 25, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 180, 200, 250, 300, 350, 400, 450, 500, 600, 700, 800, 900, 1000][16:],
               [2.789e-10, 7.248e-11, 2.418e-11, 9.518e-12, 3.725e-12, 1.585e-12, 6.967e-13, 1.454e-13, 3.614e-14, 1.170e-14, 5.245e-15, 3.019e-15], "k--", lw=1, label="static table (Vallado)")
ax[1].set_xlim(300, 1050); ax[1].set_ylim(5e-16, 5e-11); ax[1].set_xlabel("altitude (km)"); ax[1].set_ylabel("density (kg m$^{-3}$)"); ax[1].legend(frameon=False, fontsize=7.5); ax[1].set_title("(b) NRLMSIS global-mean density", fontsize=9)
Fs = [70, 90, 110, 150, 200]; ax[2].semilogy(Fs, [V["derelict_550"][str(F)] for F in Fs], "o-", color=C["blue"])
ax[2].set_yticks([0.5, 1, 2, 5, 10]); ax[2].set_yticklabels(["0.5", "1", "2", "5", "10"]); ax[2].minorticks_off()
ax[2].set_xlabel("F10.7 (sfu)"); ax[2].set_ylabel("derelict decay time from 550 km (yr)"); ax[2].set_title("(c) Starlink-class derelict lifetime", fontsize=9)
save(f, "fig1_model")

# Fig 2: R_eff vs N
Ns = sorted(int(k.split("N")[1]) for k in S if k.startswith("scan550_N"))
f, ax = plt.subplots(1, 2, figsize=(9.6, 3.6))
sub = [N for N in Ns if S[f"scan550_N{N}"]["runaway"] < S[f"scan550_N{N}"]["n"]]
R = np.array([S[f"scan550_N{N}"]["R_eff"] for N in sub])
med = [np.median([r["R_eff"] for r in load(f"scan550_N{N}")]) for N in sub]
ax[0].errorbar(sub, R[:, 0], yerr=[R[:, 0] - R[:, 1], R[:, 2] - R[:, 0]], fmt="o", color=C["blue"], capsize=3, label="simulation, mean and 95% CI")
ax[0].plot(sub, med, "x", color=C["orange"], label="seed median")
fit = json.load(open("results/fit.json")) if __import__("os").path.exists("results/fit.json") else None
if fit:
    nn = np.logspace(3, np.log10(fit["Ncrit"] * 1.6), 200); ax[0].plot(nn, fit["alpha"] * nn + fit["beta"] * nn ** 2, color=C["green"], label="closed form αN + βN²")
    ax[0].axvspan(fit["Ncrit_lo"], fit["Ncrit_hi"], color=C["grey"], alpha=0.15, lw=0)
v1 = {100: 6.2e-5, 316: 1.5e-4, 1000: 4.7e-4, 3162: 1.3e-3, 10000: 6e-3, 25000: 2.8e-2, 50000: 3.5e-2, 100000: 0.31, 150000: 0.79, 200000: 1.92}

ax[0].axhline(1, color="k", lw=0.8); ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_ylim(1e-3, 30); ax[0].set_xlim(700, 2e5)
ax[0].set_xlabel("satellites in one 550 km shell, N"); ax[0].set_ylabel("type reproduction number $R$"); ax[0].legend(frameon=False, fontsize=7.5, loc="upper left"); ax[0].set_title("(a) reproduction number", fontsize=9)
cat = np.array([S[f"scan550_N{N}"]["ecat_yr"] for N in Ns]); kill = np.array([S[f"scan550_N{N}"]["kill_yr"] for N in Ns])
okm = np.array([S[f"scan550_N{N}"]["runaway"] == 0 for N in Ns]); Na = np.array(Ns)
ax[1].loglog(Na[okm], cat[okm, 0], "o-", color=C["orange"], label="catastrophic collisions per year (expected)")
ax[1].loglog(Na[okm], kill[okm, 0] / Na[okm] * 100, "o-", color=C["blue"], label="satellites disabled by debris (% of fleet per year)")
ax[1].axhline(1, color="k", lw=0.8); ax[1].axhline(0.5, color=C["blue"], lw=0.8, ls=":"); ax[1].text(1.1e3, 0.56, "= assumed random failure rate", fontsize=7.5, color=C["blue"])
ax[1].set_xlabel("satellites in one 550 km shell, N"); ax[1].set_ylabel("rate"); ax[1].legend(frameon=False, fontsize=7.5); ax[1].set_title("(b) steady collision activity, no strike needed", fontsize=9)
save(f, "fig2_scan")
print("figs 1-2 done")

# Fig 3: solar + ops tornado
if "ops_F70" in S:
    f, ax = plt.subplots(1, 2, figsize=(9.6, 3.7), gridspec_kw=dict(width_ratios=[1, 1.55]))
    Fs = [110, 150, 200]; R = np.array([S[f"ops_F{F}"]["R_eff"] for F in Fs]); b = S["scan550_N50000"]["R_eff"]
    ax[0].axhspan(b[1], b[2], color=C["grey"], alpha=0.18, lw=0); ax[0].axhline(b[0], color=C["grey"], lw=1)
    ax[0].text(135, b[0] * 1.06, "cycle-resolved baseline", fontsize=7.5, color=C["grey"]); ax[0].annotate("70 sfu: all five\nhistories collapse", xy=(72, 0.9), xytext=(74, 0.55), fontsize=7.5, color=C["orange"], arrowprops=dict(arrowstyle="->", color=C["orange"])); ax[0].set_xlim(65, 205); ax[0].set_ylim(0.04, 1.0)
    ax[0].errorbar(Fs, R[:, 0], yerr=[R[:, 0] - R[:, 1], R[:, 2] - R[:, 0]], fmt="o-", color=C["blue"], capsize=3)
    ax[0].set_yscale("log"); ax[0].set_xlabel("fixed F10.7 (sfu)"); ax[0].set_ylabel("$R$ at N = 50,000"); ax[0].set_title("(a) solar activity", fontsize=9)
    T5 = json.load(open("paper/tables_auto.json"))["t5"]["rows"][2:]
    T5 = [r for r in T5 if not r[0].startswith("Static")]
    lab = [r[0].replace("_{cat}", "cat") for r in T5]; val = []
    for r in T5:
        val.append(30.0 if r[2] == "–" else float(r[2].replace(",", "")))
    y = np.arange(len(lab))[::-1]; col = [C["orange"] if v > 1 else C["blue"] for v in val]
    ax[1].barh(y, np.log10(val), color=col, height=0.62); ax[1].axvline(0, color="k", lw=0.8)
    ax[1].set_yticks(y); ax[1].set_yticklabels(lab, fontsize=6.8); ax[1].set_xticks(np.log10([0.1, 0.2, 0.5, 1, 2, 5, 10, 30])); ax[1].set_xticklabels(["0.1", "0.2", "0.5", "1", "2", "5", "10", "collapse"], fontsize=7.5)
    ax[1].set_xlim(np.log10(0.08), np.log10(30)); ax[1].set_xlabel("$R$ relative to baseline"); ax[1].grid(axis="y", visible=False); ax[1].set_title("(b) one-at-a-time sensitivity", fontsize=9)
    save(f, "fig3_solar_ops")
# Fig 4: starmind
import os
if os.path.exists("results/sm_phase1_fccmin_env.json"):
    f, ax = plt.subplots(1, 2, figsize=(9.6, 3.6), sharey=False)
    styles = {("sm", "fccmin", "env"): (C["orange"], "-"), ("sm", "hirel", "bus"): (C["blue"], "-"), ("smne", "fccmin", "env"): (C["orange"], "--"), ("smne", "hirel", "bus"): (C["blue"], "--")}
    names = {("sm", "fccmin", "env"): "baseline ops, bus–array, ejecta", ("sm", "hirel", "bus"): "high reliability, bus–bus, ejecta",
             ("smne", "fccmin", "env"): "baseline ops, bus–array, no ejecta", ("smne", "hirel", "bus"): "high reliability, bus–bus, no ejecta"}
    for a, sc, tot in ((ax[0], "phase1", 199880), (ax[1], "full", 1e6)):
        for key, (c, ls) in styles.items():
            R_ = load(f"{key[0]}_{sc}_{key[1]}_{key[2]}")
            if not R_: continue
            for j, r in enumerate(R_):
                na = np.array(r["Y"]["NA"]); last = int(np.max(np.nonzero(na)[0])) if na.any() else 0
                a.plot(2030.5 + np.arange(last + 1), na[:last + 1] / 1e3, color=c, ls=ls, lw=1.1, label=names[key] if j == 0 else None)
                if r["runaway"] is not None: a.plot(2030.5 + last, na[last] / 1e3, "x", color=c, ms=6, mew=1.6)
        for yr, fr in ((2033, 0), (2035, 0.1), (2038, 0.5), (2040, 1.0)): a.plot(yr, fr * tot / 1e3, "o", mfc="none", color=C["grey"], ms=5)
        a.plot([2033, 2035, 2038, 2040, 2080], np.array([0, .1, .5, 1, 1]) * tot / 1e3, color=C["grey"], ls=":", lw=1, label="deployment milestones (target)")
        a.set_xlim(2030, 2060); a.set_xlabel("year"); a.set_ylabel("controlled satellites (thousands)")
    ax[0].set_title("(a) shells cleared below 600 km", fontsize=9); ax[1].set_title("(b) all six shell groups", fontsize=9); ax[0].legend(frameon=False, fontsize=7, loc="center right")
    save(f, "fig4_starmind")
print("figs done")
