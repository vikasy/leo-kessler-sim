"""On-board estimation by average consensus with the distributed stopping rule of
Yadav & Salapaka (Allerton 2007), on the inter-satellite-link graph of one shell.
Graph: P planes x S satellites, each linked to 2 in-plane and 2 cross-plane neighbours (a torus).
Algorithm I: every D steps (D = graph diameter) max- and min-consensus are restarted from the current
averaging states; D steps later every node holds beta(j) = max x(T_j) - min x(T_j) and stops if beta < rho.
Max/min consensus reach the global extremes in exactly <= D steps, so beta(j) is evaluated directly here."""
import json, time, numpy as np
import kessler_sim2 as ks
def run(P, S, x0, rho_rel, eps=0.2, kmax=2_000_000):
    x = x0.astype(float).copy(); D = P // 2 + S // 2; mean = x.mean(); k = 0
    while k < kmax:
        b = x.max() - x.min()                       # value every node holds at step k + D
        if b < rho_rel * abs(mean): return k + D, D, b, abs(x - mean).max()
        for _ in range(D):
            x = x + eps * (np.roll(x, 1, 0) + np.roll(x, -1, 0) + np.roll(x, 1, 1) + np.roll(x, -1, 1) - 4 * x)
        k += D
    return None, D, b, None
rng = np.random.default_rng(1); out = {"stop": [], "detect": {}}
for P, S in ((72, 22), (100, 100), (200, 250), (250, 400)):
    N = P * S
    for rho in (0.05, 0.01):
        x0 = rng.poisson(3.0, (P, S))               # local impact counts over the sensing window
        t0 = time.time(); k, D, b, err = run(P, S, x0, rho)
        out["stop"].append(dict(P=P, S=S, N=N, rho=rho, D=D, iters=k, err_rel=float(err / x0.mean()), hours_50ms=k * 0.05 / 3600, hours_500ms=k * 0.5 / 3600))
        print(out["stop"][-1], round(time.time() - t0, 1), flush=True)
# ---- can the fleet detect a fresh breakup from on-board impact counts?
YR = ks.YR; n1mm_leo = 0.30 * 230e6
hc = np.array([552.5e3]); cfg = ks.Cfg(); n10, n1 = ks.bg_profile(hc, cfg); dens_mm = float(n1[0]) * n1mm_leo / cfg.bg_n1_leo      # per m^3 at 550 km, >1 mm
def detect(name, N, area, m_break, khat, tau_frag_yr=0.2, spread_km=400.0):
    v = khat * np.sqrt(ks.MU / (ks.RE + 550e3)); base = dens_mm * v * area * N * 86400.0                  # impacts/day, whole fleet
    nfrag = 0.1 * m_break ** 0.75 * 0.001 ** -1.71
    vol = 4 * np.pi * (ks.RE + 550e3) ** 2 * spread_km * 1e3
    phit = N * area * v * tau_frag_yr * YR / vol; extra = nfrag * phit; rate = extra / (tau_frag_yr * 365.25)  # extra impacts/day while the cloud lasts
    days = next((d for d in np.arange(0.05, 400, 0.05) if rate * d >= 5 * np.sqrt(base * d)), None)       # 5-sigma excess in fleet total
    out["detect"][name] = dict(N=N, area=area, base_per_day=base, frag_mm=nfrag, extra_total=extra, extra_per_day=rate, days_5sigma=None if days is None else float(days), per_sat_per_year=base / N * 365.25)
    print(name, out["detect"][name])
detect("starlink_50k_strike", 50000, 25.0, 270.0, 0.81); detect("starlink_50k_satsat", 50000, 25.0, 520.0, 0.81); detect("starlink_100k_satsat", 100000, 25.0, 520.0, 0.81)
detect("dc_20k_satsat", 20000, 500.0, 5600.0, 1.0); detect("dc_200k_satsat", 199880, 500.0, 5600.0, 1.0)
json.dump(out, open("results/consensus.json", "w"), indent=1)
