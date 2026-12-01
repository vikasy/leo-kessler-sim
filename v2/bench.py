"""Benchmarks against published work.
 (1) Kessler & Anz-Meador (2001) / Lewis & Kessler (2025) / Lewis (2026) runaway threshold, no avoidance.
 (2) Thiele et al. (2025) single-shell no-manoeuvre collision rate (CRASH Clock example).
 (3) Solar-cycle swing of the admissible population (cf. Parker, Brown & Linares 2025)."""
import json, numpy as np, kessler_sim2 as ks
RE, MU = 6378.137e3, 3.986004418e14
out = {}
# ---- (1) analytic threshold  RN = 4 pi a^3 Vo rho CD / (N0 W (m/A) V sigma_f)
d = np.load("atmos_msis.npz"); F, alt, rho = d["F"], d["alt_km"], d["rho"]
def rho_at(h, f): return float(np.exp(np.interp(f, F, [np.interp(h, alt, np.log(r)) for r in rho])))
a = RE + 550e3; Vo = np.sqrt(MU / a)
def RN(rho_, N0, mA, sig, W=1.1, V=7500.0, CD=2.2): return 4 * np.pi * a ** 3 * Vo * rho_ * CD / (N0 * W * mA * V * sig)
# the simulator's own fragment statistics for the reference breakup
cfg = ks.Cfg(); rng = np.random.default_rng(1)
v53 = float(ks._VREL[26, 26] * np.sqrt(MU / (RE + 550e3)))          # collision-weighted encounter speed at 53 deg
mcrit = 8e4 * 260.0 / v53 ** 2
n0, mA, rf = [], [], []
for k in range(200):
    o = ks.Pop(); ks.breakup(o, cfg, rng, 550e3, np.radians(53), 270.0, 1, 0.0, mcrit)
    m = o.alive[:o.n] & o.cat[:o.n]
    n0.append((o.w[:o.n][m]).sum()); mA.append(np.mean(2.2 / o.B[:o.n][m])); rf.append(np.mean(o.reff[:o.n][m]))
N0s, mAs, rfs = float(np.mean(n0)), float(np.mean(mA)), float(np.mean(rf))
sig_sim = np.pi * (2.0 + rfs) ** 2
out["sim_frag"] = dict(N0=N0s, mA=mAs, r_f=rfs, sigma_f=sig_sim, mcrit=mcrit, v53=v53)
rows = {}
for lab, f in (("F130", 130.0), ("F70", 70.0), ("F200", 200.0)):
    r_ = rho_at(550.0, f)
    rows[lab] = dict(rho=r_, lewis_params=RN(r_, 112, 102.0, sig_sim), sim_params=RN(r_, N0s, mAs, sig_sim), lewis_all=RN(r_, 112, 102.0, 12.0))
out["kam_analytic"] = rows
# share of shattering-capable fragments born with perigee at or above the shell (the others leave it from apogee downward)
fr = []
for k in range(100):
    o = ks.Pop(); ks.breakup(o, cfg, rng, 550e3, np.radians(53), 270.0, 1, 0.0, mcrit); m = o.alive[:o.n] & o.cat[:o.n]
    q = o.a[:o.n][m] * (1 - o.e[:o.n][m]); fr.append(np.mean(q >= a - 5e3))
out["frac_perigee_in_shell"] = float(np.mean(fr))
try:
    st = {N: float(np.mean([r["r_BB"] for r in json.load(open(f"results/kamstat_N{N}.json"))["runs"]])) for N in (5000, 10000, 20000)}
    out["kam_static130_threshold"] = float(1 / np.mean([st[N] / N for N in st]))
except FileNotFoundError: pass
S = {}
for N in (2000, 5000, 10000, 20000, 40000):
    try:
        R = json.load(open(f"results/kam_N{N}.json"))["runs"]
    except FileNotFoundError: continue
    ok = [r for r in R if r["runaway"] is None]
    bb = np.array([r["r_BB"] for r in ok]); S[N] = dict(n=len(ok), runaway=len(R) - len(ok), rBB=float(bb.mean()), se=float(bb.std(ddof=1) / np.sqrt(len(bb))), cat_yr=float(np.mean([r["cat_post"] for r in ok]) / 45))
out["kam_sim"] = S
Ns = np.array([n for n in S if S[n]["runaway"] == 0], float); bb = np.array([S[int(n)]["rBB"] for n in Ns])
slope = float((Ns * bb).sum() / (Ns ** 2).sum()); out["kam_sim_threshold"] = 1 / slope
bs = []
rg = np.random.default_rng(0)
allr = {int(n): np.array([r["r_BB"] for r in json.load(open(f"results/kam_N{int(n)}.json"))["runs"] if r["runaway"] is None]) for n in Ns}
for _ in range(2000):
    m = np.array([rg.choice(allr[int(n)], len(allr[int(n)])).mean() for n in Ns]); bs.append(1 / ((Ns * m).sum() / (Ns ** 2).sum()))
out["kam_sim_threshold_ci"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
F_ = {}
for N in (2000, 5000, 10000, 15000, 25000):
    try: R = json.load(open(f"results/kamfull_N{N}.json"))["runs"]
    except FileNotFoundError: continue
    ok = [r for r in R if r["runaway"] is None]
    F_[N] = dict(n=len(R), runaway=len(R) - len(ok), R=float(np.mean([r["R_eff"] for r in ok])) if ok else None, cat_yr=float(np.mean([r["cat_post"] for r in ok]) / 45) if ok else None)
out["noavoid_full"] = F_
# ---- (2) CRASH Clock single-shell example (Thiele et al. 2025): 30 km shell, n = 2e-7 /km^3, sigma = 300 m^2, v = 10 km/s -> 2.2e-6 /s
# The simulator has no active-active channel (one operator's working satellites are assumed never to hit each other),
# so the comparison is analytic: our kernel applied to the same shell with the satellites left uncontrolled.
Vv = json.load(open("results/validate.json")); kh = Vv["khat"]; k5353 = float(kh["53_53"] if isinstance(kh, dict) and "53_53" in kh else 0.81)
def aa_rate(N, thick_km, sigma, h=565e3):
    r = RE + h; return np.sqrt(MU / r) / (4 * np.pi * r ** 2 * thick_km * 1e3) * k5353 * N ** 2 / 2 * sigma * 86400 * 365.25
th = 0.09 * 365.25      # Thiele et al. print 0.09 per day (tau = 11 d), which is their Eq. 1 with its factor 1/2
out["crash"] = dict(khat=k5353, ours_per_yr=aa_rate(3620, 30.0, 300.0), thiele_per_yr=th, ratio=th / aa_rate(3620, 30.0, 300.0), incl_factor=(4 / 3) / k5353,
                    lost_control_50k_30km_per_day=aa_rate(50000, 30.0, np.pi * 4.0 ** 2, 550e3) / 365.25,
                    lost_control_10k_30km_days=365.25 / aa_rate(10000, 30.0, np.pi * 4.0 ** 2, 550e3))
# ---- (3) solar swing of the governor model's cap (R_hat = 0.25), 550 km, baseline operations
P = json.load(open("results/reduced.json"))["P"]; V = json.load(open("results/validate.json"))["derelict_550"]
def Rhat(N, tau, s=1.0, eta=0.99, p=0.95, gf=0.005, tau0=2.3):
    phi = gf + (1 - p) / 7.0
    bb = N * s * (P["b"] + P["b1"] * (1 - eta) + P["b2"] * phi * tau); bd = P["d"] * N * s * tau / tau0; db = P["c0"] * s + tau * N * s * ((1 - eta) * P["g"] + P["h"] * phi * tau)
    return bb + bd * db
def cap(tau, R=0.25):
    lo, hi = 1e2, 1e7
    for _ in range(80):
        mid = np.sqrt(lo * hi); lo, hi = (mid, hi) if Rhat(mid, tau) < R else (lo, mid)
    return lo
out["solar_swing"] = {f: dict(tau=V[f], cap=cap(V[f])) for f in ("70", "110", "200")}
out["solar_swing"]["ratio_200_70"] = out["solar_swing"]["200"]["cap"] / out["solar_swing"]["70"]["cap"]
json.dump(out, open("results/bench.json", "w"), indent=1)
print(json.dumps(out, indent=1))
