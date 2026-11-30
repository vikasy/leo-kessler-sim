"""Holding the lattice from local information (Part II).
Satellites in a plane keep their spacing using only what they exchange with link neighbours.
Along-track gap error r_i = s_i - s_{i-1}:  r'' = u_i - u_{i-1} + (w_i - w_{i-1}),  w = unmodelled along-track acceleration
(differential drag).  One controller, three ways of splitting it between neighbours (cf. Yadav, Salapaka & Voulgaris 2010):
  C  'plans'   : predecessor sends its commanded acceleration; follower integrates a copy of the gap model, no measurement
  O  'observer': same message, copy corrected by the follower's own link ranging (Kalman observer with a bias state)
  S  'states'  : each satellite sends its own navigation state (needs absolute navigation, e.g. GNSS)
plus U: no control.  Then a leaderless version on the plane x satellite torus (each satellite averages over 4 neighbours)."""
import json, numpy as np
from scipy.linalg import solve_discrete_are
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
T = 600.0; DAYS = 60; K = int(DAYS * 86400 / T); t_d = np.arange(K) * T / 86400
RE, MU = 6378.137e3, 3.986004418e14
# disturbance: drag on a Starlink-type satellite at 550 km, mean activity; 20% satellite-to-satellite difference; x3 for the along-track effect
rho, v, B = 2.4e-13, np.sqrt(MU / (RE + 550e3)), 2.2 * 5.0 / 260.0
a_drag = 0.5 * rho * v * v * B; sig_b = 3 * 0.2 * a_drag
par = dict(T=T, a_drag=a_drag, sig_b=sig_b, sig_n=0.1 * sig_b, sig_range=0.1, sig_gnss=5.0, ou_days=1.0)
A = np.array([[1, T, T * T / 2], [0, 1, T], [0, 0, 1.0]]); Bu = np.array([T * T / 2, T, 0.0]); C = np.array([[1.0, 0, 0]])
w0 = 2 * np.pi / (6 * 3600.0); kp, kd = w0 ** 2, 2 * 0.7 * w0
Q = np.diag([0, (par["sig_n"] * T) ** 2, (sig_b * np.sqrt(2 * T / (par["ou_days"] * 86400))) ** 2]) + 1e-18 * np.eye(3); Rm = np.array([[par["sig_range"] ** 2]])
Pk = solve_discrete_are(A.T, C.T, Q, Rm); L = (A @ Pk @ C.T / (C @ Pk @ C.T + Rm)).ravel()
eigC = np.abs(np.linalg.eigvals(A[:2, :2])); eigO = np.abs(np.linalg.eigvals(A - np.outer(L, C)))
def disturb(rng, shape):
    b = sig_b * rng.standard_normal(shape) / np.sqrt(2); x = sig_b * rng.standard_normal(shape) / np.sqrt(2); al = np.exp(-T / (par["ou_days"] * 86400))
    while True:
        yield b + x; x = al * x + np.sqrt(1 - al * al) * sig_b / np.sqrt(2) * rng.standard_normal(shape)
def chain(arch, S=22, seed=0):
    rng = np.random.default_rng(seed); s = np.zeros(S); vv = np.zeros(S); u = np.zeros(S); est = np.zeros((S, 3)); out = np.zeros(K); umax = 0.0; uacc = []; W = disturb(rng, S)
    for k in range(K):
        w = next(W); r = np.diff(s); rd = np.diff(vv); out[k] = np.sqrt(np.mean(r ** 2))
        un = np.zeros(S); un[0] = -kp * s[0] - kd * vv[0] if arch != "U" else 0.0            # satellite 0 holds its own slot
        urx = np.zeros(S)
        for i in range(1, S):                                                                # commands flow down the plane
            urx[i] = un[i - 1] + par["sig_n"] * rng.standard_normal()
            if arch == "U": continue
            if arch == "S":
                rm = (s[i] + par["sig_gnss"] * rng.standard_normal()) - (s[i - 1] + par["sig_gnss"] * rng.standard_normal()); un[i] = urx[i] - kp * rm - kd * rd[i - 1]
            else:
                un[i] = urx[i] - kp * est[i, 0] - kd * est[i, 1] - est[i, 2]
        if arch in ("C", "O"):
            for i in range(1, S):
                e = est[i].copy()
                inn = (r[i - 1] + par["sig_range"] * rng.standard_normal() - e[0]) if arch == "O" else 0.0
                est[i] = A @ e + Bu * (un[i] - urx[i]) + L * inn
        s = s + T * vv + T * T / 2 * (un + w); vv = vv + T * (un + w); uacc.append(np.mean(un[1:] ** 2)) if k * T > 2 * 86400 else None
    return out, float(np.sqrt(np.mean(uacc)))
res = {}
for arch in ("U", "C", "O", "S"):
    runs = [chain(arch, seed=q) for q in range(12)]; g = np.sqrt(np.mean([x[0] ** 2 for x in runs], 0))
    def cross(m): 
        i = np.argmax(g > m); return float(t_d[i]) if g[i] > m else None
    res[arch] = dict(rms_1d=float(g[int(86400 / T)]), rms_10d=float(g[int(10 * 86400 / T)]), rms_60d=float(g[-1]), days_to_1km=cross(1e3), days_to_10km=cross(1e4), u_rms=float(np.mean([x[1] for x in runs])), curve=g[::12].tolist())
    print(arch, {k_: v_ for k_, v_ in res[arch].items() if k_ != "curve"}, flush=True)
# ---- leaderless torus: each satellite acts on the average disagreement with its four link neighbours
def torus(P=72, S=22, seed=0, days=30):
    rng = np.random.default_rng(seed); Kt = int(days * 86400 / T); s = np.zeros((P, S)); vv = np.zeros((P, S)); est = np.zeros((P, S, 3)); u = np.zeros((P, S)); W = disturb(rng, (P, S)); g = np.zeros(Kt)
    nb = lambda x: 0.25 * (np.roll(x, 1, 0) + np.roll(x, -1, 0) + np.roll(x, 1, 1) + np.roll(x, -1, 1))
    for k in range(Kt):
        w = next(W); z = s - nb(s); g[k] = np.sqrt(np.mean((s - np.roll(s, 1, 1)) ** 2))
        un = -kp * est[..., 0] - kd * est[..., 1] - est[..., 2]
        urx = nb(u) + par["sig_n"] / 2 * rng.standard_normal((P, S))                          # neighbours' last commands, as received
        inn = z + par["sig_range"] / 2 * rng.standard_normal((P, S)) - est[..., 0]
        est = est @ A.T + Bu * (un - urx)[..., None] + L * inn[..., None]
        s = s + T * vv + T * T / 2 * (un + w); vv = vv + T * (un + w); u = un
    return g, float(np.sqrt(np.mean(u ** 2))), float(np.abs(s.mean())), float(np.sqrt(np.mean((s - s.mean()) ** 2)))
g, urms, drift, spread = torus(); res["torus"] = dict(P=72, S=22, gap_rms_end=float(np.mean(g[-500:])), gap_rms_max=float(g[200:].max()), u_rms=urms, common_drift=drift, spread=spread)
print("torus", res["torus"])
yr = 365.25 * 86400
res["meta"] = dict(par, kp=kp, kd=kd, L=L.tolist(), eig_copy=eigC.tolist(), eig_observer=eigO.tolist(), dv_per_year_O=res["O"]["u_rms"] * yr, dv_per_year_torus=urms * yr,
                   free_drift_1km_days=float(np.sqrt(2 * 1e3 / (np.sqrt(2) * sig_b)) / 86400), free_drift_10km_days=float(np.sqrt(2 * 1e4 / (np.sqrt(2) * sig_b)) / 86400))
json.dump(res, open("results/lattice.json", "w"), indent=1)
import subprocess; subprocess.run(["python3", "p2fig_lattice.py"])
