"""Two coupled shells as a nested (lower-triangular) plant, after the two-node queue example of
Yadav, Salapaka & Voulgaris (IEEE TAC 2010).  Debris only moves downward, so the upper shell (1)
affects the lower shell (2) and not the reverse.  Three ways of splitting one triangular controller
between the two shells are compared when the link between them is noisy (Theorem III.1)."""
import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.linalg import solve_discrete_are
dt = 1 / 12.0; tau1, tau2 = 23.2, 2.5; phi = 0.0121
a1, a2 = 1 - dt / tau1, 1 - dt / tau2; c = dt / tau1
# x = (N1, D1, N2, D2) deviations; u = (u1, u2) net launch-rate deviations per month
A = np.array([[1, 0, 0, 0], [phi * dt, a1, 0, 0], [0, 0, 1, 0], [0, c, phi * dt, a2]], float)
B = np.array([[1, 0], [0, 0], [0, 1], [0, 0]], float)
Q = np.diag([1e-4, 1.0, 1e-4, 1.0]); R = np.diag([1e-3, 1e-3])
X = solve_discrete_are(A, B, Q, R); F = np.linalg.solve(R + B.T @ X @ B, B.T @ X @ A)
F[0, 2:] = 0.0                                      # nested structure: shell 1 does not use shell 2's data
A1, B1 = A[:2, :2], B[:2, :1]; F11, F21, F22 = F[:1, :2], F[1:, :2], F[1:, 2:]
rho = lambda M: float(np.max(np.abs(np.linalg.eigvals(M))))
out = {"rho_centralized": rho(A - B @ F)}
def closed(kind, L=None):
    """state z = (x, xhat1); inputs: link noise n, disturbance w (attrition on N1, N2)"""
    if kind == "state":                              # B: shell 1 sends its state; static use
        Acl = A - B @ F; Bn = -B[:, 1:] @ F21; return Acl, Bn
    Z = np.zeros
    if kind == "command":                            # A: shell 1 sends its command; shell 2 integrates a copy model
        Acl = np.zeros((6, 6))
        Fx = np.vstack([np.hstack([F11, Z((1, 2))]), np.hstack([Z((1, 2)), F22])])      # feedback on true local states
        Acl[:4, :4] = A - B @ Fx; Acl[:4, 4:] = -B[:, 1:] @ F21                          # u2 uses xhat1
        Acl[4:, :2] = -B1 @ F11; Acl[4:, 4:] = A1                                        # xhat1+ = A1 xhat1 + B1 (u1 + n)
        Bn = np.vstack([Z((4, 1)), B1]); return Acl, Bn
    if kind == "observer":                           # C: as A, plus correction from shell 2's own measurement of D2
        Acl, Bn = closed("command")
        C2 = np.array([[0.0, c]])                    # what D2's innovation reveals about x1: inflow c*D1
        Acl = Acl.copy(); Acl[4:, 4:] -= L @ C2; Acl[4:, :2] += L @ C2; return Acl, Bn
# observer gain for C: place error dynamics (A1 - L C2)
from scipy.signal import place_poles
L = place_poles(A1.T, np.array([[0.0, c]]).T, [0.90, 0.93]).gain_matrix.T
rng = np.random.default_rng(0); T = 12 * 60; sig_n = 20.0; sig_w = 30.0
res = {}
for kind in ("command", "state", "observer"):
    Acl, Bn = closed(kind, L) if kind == "observer" else closed(kind)
    nz = Acl.shape[0]; ev = np.linalg.eigvals(Acl); res[kind] = dict(rho=rho(Acl), n_at_one=int(np.sum(np.abs(np.abs(ev) - 1) < 1e-9)))
    runs = []
    for s in range(200):
        z = np.zeros(nz); tr = np.zeros(T)
        for k in range(T):
            n = rng.normal(0, sig_n, Bn.shape[1]); w = np.zeros(nz); w[0] = rng.normal(0, sig_w); w[2] = rng.normal(0, sig_w)
            if kind == "command": w[4] = 0.0          # the copy model does not see shell 1's attrition
            z = Acl @ z + Bn @ n + w; tr[k] = z[2]
        runs.append(tr)
    sd = np.std(np.array(runs), axis=0); res[kind]["sd_N2_yr"] = [float(sd[12 * y - 1]) for y in (1, 5, 10, 20, 40, 60)]; res[kind]["sd_curve"] = sd.tolist()
out.update(res); out["params"] = dict(dt=dt, tau1=tau1, tau2=tau2, phi=phi, sig_n=sig_n, sig_w=sig_w)
json.dump(out, open("results/tacdemo.json", "w"))
for k in ("command", "state", "observer"): print(k, "spectral radius", round(res[k]["rho"], 6), "eigs at 1:", res[k]["n_at_one"], "sd(N2) at 1,5,10,20,40,60 yr:", [round(v) for v in res[k]["sd_N2_yr"]])
print("centralized", out["rho_centralized"])
C = dict(blue="#0072B2", orange="#D55E00", green="#009E73")
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6", "savefig.dpi": 200})
f, ax = plt.subplots(figsize=(4.8, 3.3)); t = np.arange(T) / 12
for kind, c_, lab in (("command", C["orange"], "sends its launch commands"), ("state", C["blue"], "sends its state"), ("observer", C["green"], "sends commands; receiver runs an observer")):
    ax.plot(t, res[kind]["sd_curve"], color=c_, label=lab)
ax.set_xlabel("years"); ax.set_ylabel("spread of lower-shell fleet size (satellites, 1σ)"); ax.set_ylim(0, 190); ax.legend(frameon=False, fontsize=7.5, title="Upper shell…", title_fontsize=8, loc="upper left"); f.tight_layout(); f.savefig("figs/p2_fig4.png")
