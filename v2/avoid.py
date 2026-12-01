"""Part II: does collision avoidance scale?  Manoeuvre load, retired risk, stale plans, simultaneous dodging, storms.
Encounter plane model.  A satellite meets catalogued objects at flux F (encounters per m^2 per year).  True miss vector m is
uniform in the plane; the predicted miss is m + e, e ~ N(0, sigma^2 I).  It manoeuvres when the computed collision probability
Pc = (r^2 / 2 sigma^2) exp(-d^2 / 2 sigma^2) exceeds a threshold Pt, i.e. when predicted miss d < d*.
  d*^2 = 2 sigma^2 ln(1/x),  x = 2 sigma^2 Pt / r^2      (x >= 1: no encounter can reach the threshold - 'dilution')
  manoeuvres per year      M   = F pi d*^2
  share of collisions seen eta = 1 - x
Anchors: SpaceX semi-annual report (Dec 2025 - May 2026): 36 (Gen1) and 46 (Gen2) manoeuvres per satellite-year at Pt = 3e-7;
COMSPOC (IAA SSA conf., April 2026): 7% of risk retired at Pt = 1e-4 with typical data, about 75% at 1e-6 or with 10x better data."""
import json, numpy as np, kessler_sim2 as ks, kernel
from scipy.optimize import brentq
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
YR = 365.25 * 86400; RE, MU = ks.RE, ks.MU; out = {}
def dstar(sig, Pt, r):
    x = 2 * sig ** 2 * Pt / r ** 2
    return np.where(x < 1, sig * np.sqrt(2 * np.log(1 / np.minimum(x, 1 - 1e-12))), 0.0), x
def flux(h_km, extra=0.0, v=10e3):
    cfg = ks.Cfg(); n10, _ = ks.bg_profile(np.array([h_km * 1e3]), cfg); return (float(n10[0]) + extra) * v * YR      # per m^2 per year
# ---------- 1. what Starlink's own numbers imply
F550, F480 = flux(552.5), flux(482.5); Pt = 3e-7; cal = {}
# independent measure of the flux: Thiele et al. (2025), Starlink-RSO approaches within 1 km once every 47 s (25 June 2025 catalogue).
# With about 8,000 Starlink satellites at that date (our assumption) this is an upper bound, since the partner may be another Starlink.
N_SL_2025 = 8000.0; F_TH = (YR / 47.0) / N_SL_2025 / (np.pi * 1e6); out["thiele_flux"] = dict(per_sat_per_yr_within_1km=(YR / 47.0) / N_SL_2025, F=F_TH, ratio_to_bg=F_TH / F550)
for r in (3.0, 5.0, 8.0):
    for lab, F in (("bg", F550), ("bg_x2", 2 * F550), ("bg_x4", 4 * F550), ("thiele", F_TH)):
        f = lambda s: F * np.pi * float(dstar(s, Pt, r)[0]) ** 2 - 41.0
        smax = r / np.sqrt(2 * Pt) * np.exp(-0.5)                   # sigma at which M peaks
        if f(smax) < 0: cal[f"r{r:.0f}_{lab}"] = None; continue
        s = brentq(f, 1.0, smax); d, x = dstar(s, Pt, r)
        cal[f"r{r:.0f}_{lab}"] = dict(r=r, F=F, sigma=s, dstar=float(d), x=float(x), eta=float(1 - x), man_per_coll=41.0 / (F * np.pi * r * r))
out["calib"] = cal; base = cal["r5_bg"]; print("calibration", {k: (v and {a: round(b, 4) for a, b in v.items()}) for k, v in cal.items()})
out["n10_550_per_km3"] = F550 / (10e3 * YR) * 1e9
# COMSPOC anchor: single-sigma and a lognormal spread of x
x4 = 0.93; out["comspoc_single"] = dict(sig_over_r=float(np.sqrt(x4 / 2e-4)), eta_1e6=1 - x4 / 100, eta_3e7=1 - x4 * 3e-3)
z = np.random.default_rng(0).standard_normal(400000)
def ret(xm, s, scale): return float(np.mean(np.clip(1 - xm * scale * np.exp(s * z), 0, None)))
from scipy.optimize import fsolve
sol = fsolve(lambda p: [ret(np.exp(p[0]), abs(p[1]), 1.0) - 0.07, ret(np.exp(p[0]), abs(p[1]), 0.01) - 0.75], [np.log(3.0), 2.0])
xm, sp = float(np.exp(sol[0])), float(abs(sol[1]))
out["comspoc_lognormal"] = dict(x_med_at_1e4=xm, spread=sp, check=[ret(xm, sp, 1.0), ret(xm, sp, 0.01)], eta_3e7=ret(xm, sp, 3e-3), eta_1e6_10x=ret(xm, sp, 1e-4), sig_over_r_med=float(np.sqrt(xm / 2e-4)))
print("comspoc", out["comspoc_single"], out["comspoc_lognormal"])
# ---------- 2. the trade: manoeuvres against retired risk
r = 5.0; sg = np.logspace(1, 4.2, 300); trade = {}
for P in (1e-4, 1e-5, 1e-6, 3e-7):
    d, x = dstar(sg, P, r); trade[f"{P:g}"] = dict(sigma=sg.tolist(), M=(F550 * np.pi * d ** 2).tolist(), eta=np.clip(1 - x, 0, 1).tolist(), sig_blind=r / np.sqrt(2 * P))
out["blind_sigma"] = {k: v["sig_blind"] for k, v in trade.items()}
# ---------- 3. scaling with the shell's own population (Part I: derelicts = phi N tau; spread over the altitudes they decay through)
phi, tau, band = 0.005 + 0.05 / 7.0, 2.3, 50e3
def load(N, h=550e3, other_active=0.0, sig=base["sigma"]):
    rr = RE + h; D = phi * N * tau; n_own = D / (4 * np.pi * rr ** 2 * band); n_oth = other_active / (4 * np.pi * rr ** 2 * band)
    F = flux(h / 1e3 + 2.5, n_own + n_oth); d, x = dstar(sig, Pt, r); M = F * np.pi * float(d) ** 2
    return dict(N=N, derelicts=D, M=M, total=M * N, ratio=F / F550)
sc = [load(N) for N in (10000, 25000, 50000, 100000, 200000)]
sc2 = [load(N, other_active=N) for N in (10000, 50000, 100000)]
def load2(N, sig2):                                          # a second, manoeuvring fleet of equal size in the same 50 km band, known to sig2
    rr = RE + 550e3; n2 = N / (4 * np.pi * rr ** 2 * band); d2, x2 = dstar(sig2, Pt, r); return float(n2 * 10e3 * YR * np.pi * float(d2) ** 2)
out["second_fleet"] = {str(N): dict(catalogue=load2(N, base["sigma"]), shared_100m=load2(N, 100.0), shared_30m=load2(N, 30.0)) for N in (1000, 10000, 50000)}
print("second fleet", out["second_fleet"])
out["scaling"] = sc; out["scaling_with_second_fleet"] = sc2; print("scaling", [(s["N"], round(s["M"]), f"{s['total']:.2e}") for s in sc], [(s["N"], round(s["M"])) for s in sc2])
out["cascade_days_for_b1"] = {str(s["N"]): 365.25 / s["M"] for s in sc}
# ---------- 4. stale plans: share of encounters with a manoeuvring satellite whose published path is no longer true
def stale(M3, L_h): return 1 - np.exp(-M3 * L_h / 8766.0)
lat = {"not shared (path recovered by tracking, ~2 days)": 48.0, "shared through the public screening cycle (16 h)": 16.0, "shared within an hour": 1.0, "shared within 5 minutes": 5 / 60.0}
out["stale"] = {k: {str(m): float(stale(m, L)) for m in (40, 100, 200, 400)} for k, L in lat.items()}
out["latency_for_1pct"] = {str(m): float(-np.log(0.99) * 8766.0 / m) for m in (40, 100, 200, 400)}
print("stale", out["stale"], out["latency_for_1pct"])
# ---------- 5. two satellites that both dodge
def both(policy, sig_pub=base["sigma"], sig_own=10.0, dt=None, n=6_000_000, seed=0, q_fresh=1.0):
    """One encounter-plane axis (the one an along-track burn moves).  x = position of A minus position of B at closest approach.
    Each satellite knows itself to sig_own and the other to sig_pub.  A satellite that predicts |x| < d* moves so that its predicted |x| = dt."""
    rng = np.random.default_rng(seed); d, x_ = dstar(sig_pub, Pt, r); d = float(d); dt = dt or 1.5 * d; W = 8 * sig_pub + 3 * dt
    m = rng.uniform(-W, W, n)
    eA = m + sig_pub * rng.standard_normal(n) + sig_own * rng.standard_normal(n)        # A's estimate: own (good) minus B's published (poor)
    eB = m + sig_pub * rng.standard_normal(n) + sig_own * rng.standard_normal(n)        # B's estimate: A's published (poor) minus own (good)
    mv = lambda e: np.where(np.abs(e) < d, np.sign(e) * (dt - np.abs(e)), 0.0)          # shift of x this satellite produces
    if policy == "none": xf = m
    elif policy == "one": xf = m + mv(eA)                                                # right of way: only A moves
    elif policy == "both_independent": xf = m + mv(eA) + mv(eB)
    elif policy == "both_same_data":   xf = m + 2 * mv(eA)
    elif policy == "plans":                                                             # B decides first and publishes; A sees it in time with probability q_fresh
        sB = mv(eB); fresh = rng.uniform(size=n) < q_fresh
        xf = m + sB + np.where(fresh, mv(eA + sB), mv(eA))
    p0 = r / W; p1 = np.mean(np.abs(xf) < r); moved = {"none": 0, "one": np.mean(np.abs(eA) < d)}.get(policy, np.mean(np.abs(eA) < d) + np.mean(np.abs(eB) < d))
    return dict(residual=float(p1 / p0), retired=float(1 - p1 / p0), se=float(np.sqrt(p1 * (1 - p1) / n) / p0), moves_per_flag=float(moved / max(np.mean(np.abs(eA) < d), 1e-12)))
dod = {p: both(p) for p in ("none", "one", "both_independent", "both_same_data")}
for q in (1.0, 0.9, 0.5): dod[f"plans_q{q}"] = both("plans", q_fresh=q)
out["dodge"] = dod; print("dodge", {k: (round(v["retired"], 4), round(v["se"], 4)) for k, v in dod.items()})
# ---------- 6. storms: along-track error from a density forecast that is wrong by a fraction eps, after lead time t
rho550 = 2.4e-13; v0 = np.sqrt(MU / (RE + 550e3))
def atrack(Bc, eps, t_h): return 1.5 * (0.5 * rho550 * v0 ** 2 * Bc) * eps * (t_h * 3600.0) ** 2
objs = {"Starlink-type satellite (0.04 m²/kg)": 2.2 * 5 / 260.0, "derelict, tumbling (0.11 m²/kg)": 2.2 * 12.5 / 260.0, "fragment (0.2 m²/kg)": 0.2 * 2.2}
sb = r / np.sqrt(2 * Pt)
out["storm"] = dict(sig_blind=sb, table={k: {f"eps{e}_t{t}": float(atrack(B, e, t)) for e in (0.2, 1.0, 4.0) for t in (8, 24, 72)} for k, B in objs.items()},
                    lead_h_to_blind={k: {str(e): float(np.sqrt(sb / (1.5 * 0.5 * rho550 * v0 ** 2 * B * e)) / 3600) for e in (0.2, 1.0, 4.0)} for k, B in objs.items()})
print("storm", out["storm"]["lead_h_to_blind"])
# ---------- 7. consequences for Part I
S = json.load(open("results/summary.json")); p1 = {}
for lab, key in (("0", "ops_eta0"), ("0.90", "ops_eta90"), ("0.99", "scan550_N100000"), ("0.999", "ops_eta999")):
    d_ = S[key]; p1[lab] = dict(R=d_["R_eff"][0], cat_yr=d_["cat_yr"][0], runaway=d_["runaway"], n=d_["n"])
out["part1_eta"] = p1
kk = float(kernel.khat(np.radians(53.0), np.radians(50.0))) if True else 1.0
def aa(N1, N2, k, thick_km=30.0, sigma=np.pi * 4.0 ** 2, h=550e3):
    rr = RE + h; return np.sqrt(MU / rr) / (4 * np.pi * rr ** 2 * thick_km * 1e3) * k * N1 * N2 * sigma * YR
out["khat_53_50"] = kk; out["khat_53_53"] = float(kernel.khat(np.radians(53.0), np.radians(53.0)))
out["aa"] = {f"{a}_{b}": dict(unavoided_per_yr=float(aa(a, b, kk)), missed={f"{f:g}": float(aa(a, b, kk) * f) for f in (0.5, 0.1, 0.01, 0.001)}) for a, b in ((10000, 1000), (10000, 10000), (50000, 10000), (50000, 50000))}
tgt = json.load(open("results/summary.json"))["scan550_N50000"]["cat_yr"][0]   # catastrophic collisions per year in a 50,000-satellite shell (Part I)
out["aa_required"] = {}
for (a_, b_), Mx in (((10000, 10000), 68.0), ((50000, 10000), 178.0), ((50000, 50000), 178.0)):
    f = min(1.0, tgt / aa(a_, b_, kk)); out["aa_required"][f"{a_}_{b_}"] = dict(max_missed=f, max_latency_min=float(-np.log(1 - f) * 8766.0 / (2 * Mx) * 60))
print("required", out["aa_required"])
print("part1", p1, out["aa"], kk)
# ---------- 8. is the round, one-shot model misleading?
rg = np.random.default_rng(5)
def aniso(sL, sS, n=4_000_000):
    """Elongated uncertainty: flag when Pc = r^2/(2 sL sS) exp(-(dL^2/sL^2 + dS^2/sS^2)/2) > Pt.  Returns M and eta by Monte Carlo."""
    k2 = 2 * np.log(r * r / (2 * sL * sS * Pt)); W = 6 * sL
    mL = rg.uniform(-W, W, n); mS = rg.uniform(-W, W, n); eL = sL * rg.standard_normal(n); eS = sS * rg.standard_normal(n)
    flag = ((mL + eL) / sL) ** 2 + ((mS + eS) / sS) ** 2 < k2
    return float(F550 * (2 * W) ** 2 * flag.mean()), float(np.mean((eL / sL) ** 2 + (eS / sS) ** 2 < k2))
sg0 = base["sigma"]; out["aniso"] = {}
for ratio in (1, 10, 30, 100):
    sL, sS = sg0 * np.sqrt(ratio), sg0 / np.sqrt(ratio); M_, e_ = aniso(sL, sS); out["aniso"][str(ratio)] = dict(sL=sL, sS=sS, M=M_, eta=e_)
print("aniso", out["aniso"])
LEAD = np.array([72.0, 48.0, 24.0, 12.0, 6.0])
def staged(sf, p=1.0, n=3_000_000, seed=11, policy="first"):
    """Repeated assessment at 72, 48, 24, 12 and 6 h.  sigma_k = sf (t_k/6)^p; the error shrinks by shedding independent parts."""
    g = np.random.default_rng(seed); sk = sf * (LEAD / 6.0) ** p; W = 5 * sk[0] if 2 * sk[0] ** 2 * Pt / r ** 2 < 1 else 5 * sk[1]
    def run(m):
        e = sk[-1] * g.standard_normal((len(m), 2)); flag = np.zeros(len(m), bool); errs = [e]
        for k in range(len(LEAD) - 2, -1, -1): errs.append(errs[-1] + np.sqrt(sk[k] ** 2 - sk[k + 1] ** 2) * g.standard_normal((len(m), 2)))
        errs = errs[::-1]
        for k in (range(len(LEAD)) if policy == "first" else [len(LEAD) - 1]):
            d_, x_ = dstar(sk[k], Pt, r); flag |= (np.hypot(*(m + errs[k]).T) < float(d_))
        return flag.mean()
    m = g.uniform(-W, W, (n, 2)); return float(F550 * (2 * W) ** 2 * run(m)), float(run(np.zeros((n // 6, 2))))
st_ = {}
for pol in ("last", "first"):
    lo, hi = 20.0, 700.0
    for _ in range(18):
        mid = 0.5 * (lo + hi); lo, hi = (mid, hi) if staged(mid, policy=pol, n=600_000)[0] < 41 else (lo, mid)
    M_, e_ = staged(lo, policy=pol); st_[pol] = dict(sigma_6h=lo, M=M_, eta=e_)
out["staged"] = st_; print("staged", st_)
out["dodge_sigma3km"] = {p: both(p, sig_pub=3000.0, n=3_000_000) for p in ("one", "both_independent")}
out["dodge_unequal"] = both("both_independent", n=3_000_000, sig_own=10.0) ; print("dodge 3km", {k: round(v["retired"], 3) for k, v in out["dodge_sigma3km"].items()})
# ---------- 9. fleets in separate shells; satellites in transit through another fleet's shell
def sep_factor(delta_km, s_km, band_km=30.0): return band_km * np.exp(-delta_km ** 2 / (4 * s_km ** 2)) / (2 * np.sqrt(np.pi) * s_km)
base_aa = aa(50000, 50000, kk)
out["separation"] = {f"s{s}_d{d_}": float(base_aa * sep_factor(d_, s)) for s in (1.0, 2.0, 5.0) for d_ in (0, 5, 10, 20)}
life, climb = 5.0, 5.0                                         # years of service; km per day through the other fleet's 30 km band
n_tr = lambda N: N / life * (30.0 / climb) / 365.25
out["transit"] = {str(N): dict(in_band=float(n_tr(N)), unavoided=float(aa(n_tr(N), 50000, kk)), max_missed=float(min(1.0, tgt / aa(n_tr(N), 50000, kk)))) for N in (10000, 50000)}
print("separation", out["separation"], out["transit"])
json.dump(out, open("results/avoid.json", "w"), indent=1)
# ---------- figures
C = {"1e-04": "#7570b3", "1e-05": "#1f77b4", "1e-06": "#1b9e77", "3e-07": "#d95f02"}; LB = {"1e-04": "1 in 10,000", "1e-05": "1 in 100,000", "1e-06": "1 in a million", "3e-07": "3 in 10 million"}
fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.1), dpi=200)
for k, v in trade.items():
    kk_ = f"{float(k):.0e}"; sgm = np.array(v["sigma"]); ax[0].loglog(sgm, np.maximum(v["M"], 1e-3), color=C[kk_], lw=1.6); ax[1].semilogx(sgm, 100 * np.array(v["eta"]), color=C[kk_], lw=1.6, label=LB[kk_])
ax[0].plot(base["sigma"], 41, "o", color="k", ms=5); ax[0].annotate("Starlink, reported", (base["sigma"], 41), xytext=(900, 1.2), fontsize=7, arrowprops=dict(arrowstyle="-", lw=0.5))
ax[1].plot(base["sigma"], 100 * base["eta"], "o", color="k", ms=5); ax[1].plot(np.sqrt(x4 / 2e-4) * r, 7, "s", color="k", ms=5); ax[1].annotate("typical operator\n(COMSPOC)", (np.sqrt(x4 / 2e-4) * r, 7), xytext=(14, 30), fontsize=7, arrowprops=dict(arrowstyle="-", lw=0.5))
ax[0].set_ylim(0.1, 3e3); ax[0].set_xlabel("position uncertainty at decision time (m)"); ax[0].set_ylabel("manoeuvres per satellite per year"); ax[0].set_title("(a) what it costs", fontsize=9, loc="left")
ax[1].set_xlabel("position uncertainty at decision time (m)"); ax[1].set_ylabel("share of collisions seen in time (%)"); ax[1].set_title("(b) what it buys", fontsize=9, loc="left"); ax[0].legend(*ax[1].get_legend_handles_labels(), frameon=False, fontsize=7, title="act when probability exceeds", title_fontsize=7, loc="upper left")
for a in ax: a.spines[["top", "right"]].set_visible(False); a.grid(alpha=0.2, lw=0.4)
fig.tight_layout(); fig.savefig("figs/p2_avoid1.png")
fig, ax = plt.subplots(figsize=(5.2, 3.2), dpi=200); mm = np.linspace(20, 500, 200)
for (k, L), c in zip(lat.items(), ("#d95f02", "#7570b3", "#1b9e77", "#1f77b4")):
    ax.semilogy(mm, 100 * stale(mm, L), color=c, lw=1.6); ax.text(505, 100 * stale(500, L), k.split(" (")[0].replace("shared through the public screening cycle", "public screening cycle, 16 h"), fontsize=6.8, va="center", color=c)
ax.axvline(41, color="k", lw=0.6, ls=":"); ax.text(43, 0.012, "today", fontsize=7)
ax.set_xlim(20, 500); ax.set_ylim(0.01, 100); ax.set_xlabel("manoeuvres per satellite per year"); ax.set_ylabel("encounters with an out-of-date path (%)"); ax.spines[["top", "right"]].set_visible(False); ax.grid(alpha=0.2, lw=0.4)
fig.subplots_adjust(right=0.62, bottom=0.15, left=0.13, top=0.97); fig.savefig("figs/p2_avoid2.png")
