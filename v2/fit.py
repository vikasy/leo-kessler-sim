import json, numpy as np
from analyze import load
rng = np.random.default_rng(3)
Ns = [1000, 3000, 10000, 20000, 30000, 50000, 60000, 70000, 80000, 90000, 100000]
D = {N: np.array([r["R_eff"] for r in load(f"scan550_N{N}") if r["runaway"] is None or r["R_eff"] > 0]) for N in Ns}
def crossing(m):
    x = np.log(Ns); y = np.log(m)
    for i in range(len(Ns) - 1):
        if y[i] < 0 <= y[i + 1]: return float(np.exp(x[i] + (0 - y[i]) * (x[i + 1] - x[i]) / (y[i + 1] - y[i])))
    return np.nan
mean = np.array([D[N].mean() for N in Ns]); nc = crossing(mean)
bs = [crossing(np.array([rng.choice(D[N], len(D[N])).mean() for N in Ns])) for _ in range(4000)]
lo, hi = np.nanpercentile(bs, [2.5, 97.5])
# closed form R = aN + bN^2 fitted on N <= 50,000 (weighted least squares in relative error)
fitN = np.array([N for N in Ns if N <= 50000]); y = np.array([D[N].mean() for N in fitN])
A = np.stack([fitN, fitN ** 2], 1) / y[:, None]; (al, be), *_ = np.linalg.lstsq(A, np.ones(len(fitN)), rcond=None)
ncf = (-al + np.sqrt(al ** 2 + 4 * be)) / (2 * be)
# local log-slope
sl = {f"{Ns[i]}-{Ns[i+1]}": float(np.log(mean[i + 1] / mean[i]) / np.log(Ns[i + 1] / Ns[i])) for i in range(len(Ns) - 1)}
out = dict(Ncrit=nc, Ncrit_lo=float(lo), Ncrit_hi=float(hi), alpha=float(al), beta=float(be), Ncrit_closed=float(ncf), slopes=sl,
           pred={int(N): float(al * N + be * N * N) for N in Ns}, mean={int(N): float(m) for N, m in zip(Ns, mean)},
           median={int(N): float(np.median(D[N])) for N in Ns}, frac_gt1={int(N): float(np.mean(D[N] > 1)) for N in Ns})
json.dump(out, open("results/fit.json", "w"), indent=1); print(json.dumps(out, indent=1))
