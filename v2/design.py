import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from scipy.optimize import brentq, minimize
RJ = json.load(open("results/reduced.json")); P = RJ["P"]; S = json.load(open("results/summary.json")); V = json.load(open("results/validate.json"))
L, TAU = 7.0, 2.3
C = dict(blue="#0072B2", orange="#D55E00", green="#009E73", grey="#666666", sky="#56B4E9")
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "savefig.dpi": 200})
def R(N, eta=0.99, p=0.95, gf=0.005, rb=2.0, pk=1.0, tau=TAU):
    s2 = (rb / 2) ** 2; phi = gf + (1 - p) / L
    bb = N * s2 * (P["b"] + P["b1"] * (1 - eta) + P["b2"] * phi * tau); bd = P["d"] * N * s2 * pk
    db = P["c0"] * s2 + tau * N * s2 * ((1 - eta) * P["g"] + P["h"] * phi * tau)
    return bb + bd * db, bb, bd, db
def cap(Rmax=0.25, **kw): return brentq(lambda n: R(n, **kw)[0] - Rmax, 10, 5e7)
D = {}
# elasticities at baseline, N = 50,000
base = dict(eta=0.99, p=0.95, gf=0.005, rb=2.0, pk=1.0, tau=TAU); N0 = 100000; R0 = R(N0, **base)[0]
def el(key, f):
    kw = dict(base); kw[key] = f(base[key], 1.01); return (np.log(R(N0, **kw)[0] / R0)) / np.log(1.01)
D["elast"] = dict(N=float(np.log(R(N0 * 1.01, **base)[0] / R0) / np.log(1.01)), rb=el("rb", lambda x, k: x * k), tau=el("tau", lambda x, k: x * k), pk=el("pk", lambda x, k: x / k) * -1,
                  one_minus_eta=el("eta", lambda x, k: 1 - (1 - x) * k), one_minus_p=el("p", lambda x, k: 1 - (1 - x) * k), gf=el("gf", lambda x, k: x * k))
D["R0"] = R0; D["split"] = [float(x) for x in R(N0, **base)[1:]]
# caps at R <= 0.25
tiers = [("Baseline (99% avoid, 95% disposal, 0.5%/yr)", dict(eta=0.99, p=0.95, gf=0.005)), ("Pessimistic (90%, 85%, 2%/yr)", dict(eta=0.90, p=0.85, gf=0.02)),
         ("Excellent (99.9%, 99%, 0.2%/yr)", dict(eta=0.999, p=0.99, gf=0.002)), ("Perfect operations (no derelicts, full avoidance of tracked objects)", dict(eta=1.0, p=1.0, gf=0.0))]
D["caps"] = [[lab, cap(rb=2.0, **kw), cap(rb=1.0, **kw), cap(rb=2.0, pk=0.3, **kw), cap(Rmax=0.5, rb=2.0, **kw)] for lab, kw in tiers]
D["ceiling2"] = cap(rb=2.0, eta=1.0, p=1.0, gf=0.0); D["ceiling1"] = cap(rb=1.0, eta=1.0, p=1.0, gf=0.0)
# required disposal reliability for a target N (gf fixed), 2 m bus
req = {}
for N in (20000, 40000, 60000, 80000, 100000):
    row = {}
    for gf in (0.005, 0.001):
        f = lambda q: R(N, p=1 - q, gf=gf)[0] - 0.25
        row[str(gf)] = (None if f(0.0) > 0 else (1.0 if f(1.0) < 0 else float(brentq(f, 0.0, 1.0))))   # q = allowed disposal failure fraction
    req[N] = row
D["req"] = req
# least-effort operations (illustrative costs): minimise cA/(1-eta) + cP/(1-p) + cG/gf  s.t. R <= 0.25
def effort(N, w):
    x0 = np.log([0.01, 0.05, 0.005])
    obj = lambda x: w[0] / np.exp(x[0]) + w[1] / np.exp(x[1]) + w[2] / np.exp(x[2])
    con = dict(type="ineq", fun=lambda x: 0.25 - R(N, eta=1 - np.exp(x[0]), p=1 - np.exp(x[1]), gf=np.exp(x[2]))[0])
    r = minimize(obj, x0, constraints=[con], bounds=[(np.log(1e-4), np.log(0.5)), (np.log(1e-3), np.log(0.5)), (np.log(1e-4), np.log(0.05))], method="SLSQP")
    return (r.success, *[float(v) for v in np.exp(r.x)])
D["effort"] = {str(N): {nm: effort(N, w) for nm, w in (("equal", (1, 1, 1)), ("avoid x10", (10, 1, 1)), ("disposal x10", (1, 10, 1)), ("reliability x10", (1, 1, 10)))} for N in (60000, 80000, 100000)}
# altitude: empirical alpha_h, beta_h from Part I runs with R < 0.5
alt = {}
for h in (450, 500, 550, 600, 700):
    pts = []
    for n in (30000, 50000, 100000, 300000):
        d = S.get(f"alt_h{h}_N{n}") if h != 550 else S.get(f"scan550_N{n}")
        if d and d["runaway"] == 0 and d["R_eff"][0] < 0.8: pts.append((n, d["R_eff"][0]))
    if not pts:
        alt[h] = dict(alpha=None, beta=None, cap=None, tau=V["derelict_alt_F110"][str(h)], npts=0); continue
    if len(pts) >= 2:
        A = np.array([[n, n * n] for n, _ in pts]) / np.array([[r] for _, r in pts]); (a, b), *_ = np.linalg.lstsq(A, np.ones(len(pts)), rcond=None); b = max(b, 0.0)
        if b == 0: a = float(np.mean([r / n for n, r in pts]))
    else:
        a, b = pts[0][1] / pts[0][0], 0.0
    c25 = (-a + np.sqrt(a * a + 4 * b * 0.25)) / (2 * b) if b > 0 else 0.25 / a
    alt[h] = dict(alpha=float(a), beta=float(b), cap=float(c25), tau=V["derelict_alt_F110"][str(h)], npts=len(pts))
D["alt"] = alt
json.dump(D, open("results/design.json", "w"), indent=1, default=float); print(json.dumps(D, indent=1, default=float))
# ---- figures
f, ax = plt.subplots(1, 2, figsize=(9.6, 3.7))
for grp, c, lab in (("train", C["grey"], "fitted cases (8)"), ("test", C["blue"], "held-out cases (18)")):
    rr = [r for r in RJ["rows"] if r["grp"] == grp]
    ax[0].errorbar([r["mod"] for r in rr], [r["sim"] for r in rr], yerr=[[r["sim"] - r["lo"] for r in rr], [r["hi"] - r["sim"] for r in rr]], fmt="o", ms=4, color=c, capsize=2, lw=0.9, label=lab)
ax[0].plot([2e-3, 1], [2e-3, 1], color="k", lw=0.8); ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_xlabel("reduced model $R$"); ax[0].set_ylabel("simulated $R$ (95% CI)"); ax[0].legend(frameon=False, fontsize=8); ax[0].set_title("(a) reduced model against simulation", fontsize=9)
q = np.logspace(-3.3, -1.3, 100)
for rb, ls in ((2.0, "-"), (1.0, "--")):
    for eta, c in ((0.99, C["blue"]), (0.90, C["orange"])):
        ax[1].loglog(q * 100, [cap(rb=rb, eta=eta, p=1.0, gf=x) for x in q], color=c, ls=ls, label=f"bus radius {rb:.0f} m, avoidance {eta*100:.0f}%")
ax[1].axvline(100 * (0.005 + 0.05 / 7), color=C["grey"], ls=":", lw=1); ax[1].text(100 * (0.005 + 0.05 / 7) * 0.93, 2.9e4, "baseline", fontsize=7.5, color=C["grey"], ha="right")
ax[1].set_xlabel("derelict production, % of fleet per year"); ax[1].set_ylabel("largest shell with $R \\leq 0.25$"); ax[1].legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2); ax[1].set_yticks([3e4, 5e4, 1e5, 2e5, 4e5]); ax[1].set_yticklabels(["30,000", "50,000", "100,000", "200,000", "400,000"]); ax[1].minorticks_off(); ax[1].set_title("(b) shell capacity at 550 km", fontsize=9)
f.tight_layout(); f.savefig("figs/p2_fig2.png"); plt.close(f)
# block diagram
f, ax = plt.subplots(figsize=(9.2, 3.9)); ax.axis("off"); ax.set_xlim(0, 100); ax.set_ylim(0, 44)
def box(x, y, w, h, t, fc="#F3F5FA", ec="#333333"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3", fc=fc, ec=ec, lw=1)); ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=8)
def arr(p0, p1, t=None, c="#333333", ls="-", off=(0, 1.2)):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=10, color=c, lw=1.1, ls=ls))
    if t: ax.text((p0[0] + p1[0]) / 2 + off[0], (p0[1] + p1[1]) / 2 + off[1], t, ha="center", fontsize=7, color=c)
box(2, 28, 17, 10, "Operator\n(station-keeping,\navoidance, disposal,\nreplacement)"); box(30, 28, 20, 10, "Working fleet, N\n(controlled)")
box(62, 28, 16, 10, "Derelicts, D\n(tracked,\nuncontrolled)"); box(30, 5, 20, 10, "Breakup clouds\n> 10 cm fragments\n(trackable after a delay)"); box(62, 5, 16, 10, "1–10 cm debris\n(never trackable)", fc="#FBEFE6", ec=C["orange"])
box(84, 16, 14, 10, "Atmosphere\n(drag sink,\nsolar cycle)", fc="#EAF4EF", ec=C["green"])
arr((19, 35), (30, 35), "commands"); arr((30, 31), (19, 31), "tracking", off=(0, -2.6))
arr((50, 35), (62, 35), None); ax.text(56, 39.2, "failures,\nfailed disposal", fontsize=7, ha="center", color="#333333"); arr((70, 28), (48, 15.3), None); ax.text(53, 22.6, "collisions", fontsize=7, color="#333333", ha="right"); arr((40, 28), (40, 15.3), "missed avoidance", off=(-9, 0))
arr((50, 8), (62, 8), "each breakup"); arr((70, 15.3), (47, 28), None, c=C["orange"]); ax.text(71, 19.5, "disables\nsatellites", fontsize=7, color=C["orange"], ha="left")
arr((78, 33), (88, 26.2), None, c=C["green"]); arr((78, 10), (88, 15.8), None, c=C["green"]); ax.text(92, 9.5, "removal", fontsize=7, color=C["green"], ha="center")
arr((10, 28), (10, 21), None, ls="--"); ax.text(10, 17.5, "Only two levers reach\nthe debris side:\navoidance and disposal", fontsize=7, ha="center", style="italic")
f.tight_layout(); f.savefig("figs/p2_fig1.png"); plt.close(f)
# altitude caps
f, ax = plt.subplots(figsize=(4.6, 3.2)); hs = sorted(alt); ax.semilogy(hs, [alt[h]["cap"] for h in hs], "o-", color=C["blue"]); ax.set_xlabel("shell altitude (km)"); ax.set_ylabel("largest shell with $R \\leq 0.25$"); f.tight_layout(); f.savefig("figs/p2_fig3.png"); plt.close(f)
