import numpy as np, json, kessler_sim2 as ks
from scipy.special import ive
atm = ks.Atmos(); MU, RE, YR = ks.MU, ks.RE, ks.YR
def decay(h0, B, F, e0=0.0, kinghele=True, dt=86400.0, tmax=300):
    a = RE + h0 * 1e3                                    # semi-major axis altitude h0
    e = e0; t = 0.0; lr, H = atm.profile(F)
    while a * (1 - e) - RE > 200e3 and t < tmax * YR:
        hp = a * (1 - e) - RE; rho = np.exp(np.interp(hp, atm.alt, lr)); Hh = np.interp(hp, atm.alt, H)
        if kinghele:
            z = min(a * e / Hh, 500); da = -rho * B * np.sqrt(MU * a) * (ive(0, z) + 2 * e * ive(1, z)); de = -rho * B * np.sqrt(MU / a) * (ive(1, z) + 0.5 * e * (ive(0, z) + ive(2, z)))
        else:
            da = -rho * B * np.sqrt(MU * a); de = da / a * e
        step = min(dt * max(1.0, 0.002 * a / max(abs(da) * 86400, 1e-9)), 30 * 86400.0)
        a += da * step; e = max(e + de * step, 0.0); t += step
    return t / YR
out = {}
Bd = 2.2 * 12.5 / 260
out["derelict_550"] = {F: decay(550, Bd, F) for F in (70, 90, 110, 150, 200)}
out["derelict_alt_F110"] = {h: decay(h, Bd, 110) for h in (400, 450, 500, 550, 600, 650, 700, 800)}
out["dc_derelict_F110"] = {h: decay(h, 2.2 * 500 / 2800, 110) for h in (560, 575, 700, 725, 960, 985)}
out["frag_e"] = {e: (decay(550, 2.2 * 0.13, 110, e0=e, kinghele=True), decay(550, 2.2 * 0.13, 110, e0=e, kinghele=False)) for e in (0.0, 0.01, 0.03, 0.05)}
lr, H = atm.profile(110.0)
out["dv_550"] = {F: 0.5 * np.exp(np.interp(550e3, atm.alt, atm.profile(F)[0])) * MU / (RE + 550e3) * (2.2 * 5 / 260) * YR for F in (70, 110, 150, 200)}
from kernel import khat as _kh
out["khat"] = {f"{a}-{b}": float(_kh(np.radians(a), np.radians(b))) for a, b in ((53, 53), (29, 29), (97.7, 97.7), (29, 97.7), (30, 97.7), (53, 80), (53, 97))}
out["vrel_kms"] = {f"{a}-{b}": float(ks._VREL[min(int(a / 2), 89), min(int(b / 2), 89)] * np.sqrt(MU / (RE + 550e3)) / 1e3) for a, b in ((29, 29), (53, 53), (97.7, 97.7), (29, 97.7))}
out["dc_derelict_123"] = {h: decay(h, 2.2 * 500 / 2800, 123) for h in (700, 725)}
rng = np.random.default_rng(0); f = np.concatenate([ks.f107_series(np.random.default_rng(s), 110, 10 * 86400.0) for s in range(50)])
out["f107_mean"] = float(f.mean()); out["f107_p5_p95"] = [float(np.percentile(f, 5)), float(np.percentile(f, 95))]
print(json.dumps(out, indent=1, default=float)); json.dump(out, open("results/validate.json", "w"), default=float)
