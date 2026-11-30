"""Fleet self-census by average consensus with the distributed stopping rule (Yadav & Salapaka 2007), on a link graph with dead satellites.
Each working satellite starts from purely local numbers:
   d_i  = how many of its four link slots are silent        -> fleet mean / 4 estimates the failed fraction
   q_i  = its own drag-derived density (20% scatter)          -> fleet mean estimates density at the shell
Averaging, max- and min-consensus run only over working links. The restart interval Db must be at least the graph diameter;
with dead satellites the diameter is unknown on board, so a design bound Db = P + S (twice the intact diameter) is used and checked."""
import json, time, numpy as np
def nbrs(M):
    return [(np.roll(M, 1, 0), 1, 0), (np.roll(M, -1, 0), -1, 0), (np.roll(M, 1, 1), 1, 1), (np.roll(M, -1, 1), -1, 1)]
def component(M):
    lab = np.zeros(M.shape, bool); i0 = tuple(np.argwhere(M)[0]); lab[i0] = True; steps = 0
    while True:
        new = lab.copy()
        for sh, ax in ((1, 0), (-1, 0), (1, 1), (-1, 1)): new |= np.roll(lab, sh, ax)
        new &= M
        if (new == lab).all(): return lab, steps
        lab = new; steps += 1
def run(M, x0, rho_abs, Db, eps=0.2, kmax=400000):
    x = np.where(M, x0, 0.0).astype(float); mean = x[M].mean(); k = 0; deg_w = [(np.roll(M, sh, ax) & M) for sh, ax in ((1, 0), (-1, 0), (1, 1), (-1, 1))]
    while k < kmax:
        mx = np.where(M, x, -np.inf); mn = np.where(M, x, np.inf); xs = x.copy()
        for _ in range(Db):                                                  # averaging and the two extreme-value protocols, same links
            acc = np.zeros_like(x)
            for (sh, ax), ok in zip(((1, 0), (-1, 0), (1, 1), (-1, 1)), deg_w):
                acc += np.where(ok, np.roll(x, sh, ax) - x, 0.0)
                mx = np.where(ok, np.maximum(mx, np.roll(mx, sh, ax)), mx); mn = np.where(ok, np.minimum(mn, np.roll(mn, sh, ax)), mn)
            x = x + eps * acc
        k += Db
        agreed = bool(np.ptp(mx[M]) == 0 and np.ptp(mn[M]) == 0)             # did every node end up holding the same two numbers?
        beta = (mx[M] - mn[M]).max()
        if beta < rho_abs:
            return dict(iters=k, agreed=agreed, beta=float(beta), err=float(np.abs(x[M] - mean).max()), mean=float(mean), est=float(x[M].mean()), drift=float(abs(x[M].mean() - mean)))
    return None
rng = np.random.default_rng(3); out = []
for P, S in ((72, 22), (200, 250)):
    for name, f in (("none", 0.0), ("1% at random", 0.01), ("5% at random", 0.05), ("10% at random", 0.10), ("one whole plane", -1), ("5% at random + one plane", -5)):
        M = np.ones((P, S), bool)
        if f > 0: M &= rng.uniform(size=(P, S)) > f
        if f in (-1, -5): M[P // 3, :] = False
        if f == -5: M &= rng.uniform(size=(P, S)) > 0.05
        M0 = M.copy(); M, ecc = component(M); Db = P + S
        dead_links = sum((~np.roll(M0, sh, ax)).astype(float) for sh, ax in ((1, 0), (-1, 0), (1, 1), (-1, 1)))
        dens = 1.0 + 0.2 * rng.standard_normal((P, S))
        t0 = time.time(); a = run(M, dead_links, 0.01 * 4, Db); b = run(M, dens, 0.01, Db)
        ftrue = 1 - M0.mean(); row = dict(P=P, S=S, case=name, working=int(M.sum()), isolated=int(M0.sum() - M.sum()), f_true=float(ftrue), f_est=a["est"] / 4, f_err_max=a["err"] / 4, iters_census=a["iters"], agreed=a["agreed"] and b["agreed"],
                   dens_err=b["err"], iters_dens=b["iters"], ecc_from_seed=ecc, Db=Db, min_50ms=max(a["iters"], b["iters"]) * 0.05 / 60)
        out.append(row); print(row, round(time.time() - t0, 1), flush=True)
json.dump(out, open("results/consensus2.json", "w"), indent=1)
