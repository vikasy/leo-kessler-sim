"""Checks that the reproduction number predicts the simulated dynamics (results/lineage.json).

1. Progeny: in a quiet shell (fixed F10.7, no background, no transit) every breakup descended from
   the injected strike carries a generation tag, through derelicts as well as fragments. Below
   threshold the expected total progeny, in reference-breakup equivalents, is R/(1 - R); the ratio
   of successive generations estimates R directly.
2. Generation interval: the time from a parent breakup to each offspring breakup, from the
   strike's own offspring (generation 2), which all share the strike time.
3. Growth: above threshold the Euler-Lotka relation 1 = R * Int exp(-r a) g(a) da links R and the
   generation-interval distribution g to the exponential growth rate r of the breakup rate, which
   is measured independently from long runs with a constant fleet.
"""
import json, os, glob, numpy as np
from scipy.optimize import brentq
rng = np.random.default_rng(11)


def load(nm):
    fn = f"results/{nm}.json"
    return json.load(open(fn))["runs"] if os.path.exists(fn) else []


def boot(x, f=np.mean, n=4000):
    x = np.asarray(x, float)
    if len(x) < 2:
        return [float(f(x)) if len(x) else float("nan")] * 3
    b = [f(rng.choice(x, len(x))) for _ in range(n)]
    return [float(f(x)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def progeny(nm):
    R = [r for r in load(nm) if r["runaway"] is None and r.get("t_strike") is not None]
    if not R:
        return None
    Rm = boot([r["R_eff"] for r in R])
    tot = [sum(r["lin_w"][2:]) for r in R]
    g2 = np.array([r["lin_w"][2] for r in R]); g3 = np.array([r["lin_w"][3] for r in R])
    ratio = boot(np.arange(len(R)), f=lambda i: g3[i.astype(int)].sum() / max(g2[i.astype(int)].sum(), 1e-9)) if len(R) > 1 else [np.nan] * 3
    return dict(n=len(R), R=Rm, progeny_meas=boot(tot), progeny_pred=Rm[0] / (1 - Rm[0]) if Rm[0] < 1 else float("inf"),
                gen2=float(g2.mean()), gen3=float(g3.mean()), g3_over_g2=ratio)


def gen_interval(names):
    """Generation-interval sample [yr] from generation-2 lineage breakups, weighted by breakup size."""
    a, w = [], []
    for nm in names:
        for r in load(nm):
            for ev in r.get("lin_ev", []):
                g, t, tp, wt = ev[:4]
                if int(g) == 2:
                    a.append(t - tp); w.append(wt)
    return np.array(a), np.array(w)


def expected_interval(names):
    """Expected-value generation interval: timing of generation-1 offspring (catastrophic directly,
    disabled satellites via the derelict age at breakup), from the run accumulators."""
    cats, kills, ages = np.zeros(80), np.zeros(80), []
    rbd, rdb, rbb = [], [], []
    for nm in names:
        for r in load(nm):
            ts = r.get("t_strike")
            if ts is None or r["runaway"] is not None:
                continue
            k0 = int(ts)
            c = np.array(r["g1_cat_t"][k0:]); k = np.array(r["g1_kill_t"][k0:])
            cats[:len(c)] += c; kills[:len(k)] += k; ages += r.get("der_age", [])
            rbb.append(r["r_BB"]); rbd.append(r["r_BD"]); rdb.append(r["r_DB"])
    if not rbb:
        return None
    ages = np.array(ages)
    # density on yearly bins: direct path, and kill time convolved with derelict age-at-breakup
    pc = cats / max(cats.sum(), 1e-12); pk = kills / max(kills.sum(), 1e-12)
    pa = np.histogram(ages, bins=np.arange(0, 81))[0].astype(float); pa /= max(pa.sum(), 1)
    pd = np.convolve(pk, pa)[:80]
    wbb = np.mean(rbb); wbd = np.mean(rbd) * np.mean(rdb)
    g = (wbb * pc + wbd * pd) / (wbb + wbd)
    a = np.arange(80) + 0.5
    return dict(g=g.tolist(), mean=float((g * a).sum()), share_direct=float(wbb / (wbb + wbd)),
                mean_direct=float((pc * a).sum()), mean_derelict=float((pd * a).sum()), age_mean=float(ages.mean()) if len(ages) else np.nan)


def euler_lotka(R, g):
    g = np.asarray(g); a = np.arange(len(g)) + 0.5
    if R <= 0:
        return np.nan
    f = lambda r: R * np.sum(g * np.exp(-r * a)) - 1.0
    try:
        return brentq(f, -0.5, 2.0)
    except ValueError:
        return np.nan


def growth(nm, t0=20, t1=None):
    """Exponential growth rate [1/yr] of the expected catastrophic-collision rate with a constant fleet."""
    out = []
    for r in load(nm):
        y = np.array(r["Y"]["cat_exp"]); end = int(r["runaway"]) if r["runaway"] is not None else len(y)
        hi = min(end - 1, t1 or len(y))
        if hi - t0 < 8:
            continue
        yy = y[t0:hi]; tt = np.arange(t0, hi)
        ok = yy > 0
        if ok.sum() < 6:
            continue
        out.append(np.polyfit(tt[ok], np.log(yy[ok]), 1)[0])
    return boot(out) if out else None


def r_by_gen(nm):
    R = load(nm)
    rdb = np.mean([r["r_DB"] for r in R])
    Ec = np.sum([r["E_cat_g"] for r in R], 0); Ek = np.sum([r["E_kill_g"] for r in R], 0); W = np.sum([r["lin_w"] for r in R], 0)
    out = {}
    for g in range(1, 4):
        if W[g] > 0:
            out[g] = float((Ec[g] + Ek[g] * rdb) / W[g])
    # later generations pooled (2 and 3), weighted by breakup weight
    w23 = W[2] + W[3]
    out["later"] = float(((Ec[2] + Ek[2] * rdb) + (Ec[3] + Ek[3] * rdb)) / w23) if w23 > 0 else float("nan")
    out["W"] = W.tolist()
    return out


def growth_window(nm, t0, t1):
    rs = []
    for r in load(nm):
        y = np.array(r["Y"]["cat_exp"]); end = int(r["runaway"]) if r["runaway"] is not None else len(y)
        hi = min(end - 1, t1)
        if hi - t0 < 6:
            continue
        tt = np.arange(t0, hi); yy = y[t0:hi]
        rs.append(np.polyfit(tt, np.log(np.maximum(yy, 1e-6)), 1)[0])
    return boot(rs)


if __name__ == "__main__":
    res = {}
    for nm in ("quiet2_N150000", "quiet2_N200000"):
        p = progeny(nm); p["R_by_gen"] = r_by_gen(nm)
        alts = [ev[4] for r in load(nm) for ev in r["lin_ev"] if int(ev[0]) == 2]
        p["gen2_alt_mean_km"] = float(np.mean(alts)); p["gen2_outside_shell"] = float(np.mean([(a < 545 or a > 560) for a in alts]))
        res[nm] = p
    ei = expected_interval(["quiet2_N150000", "quiet2_N200000"])
    res["interval"] = {k: v for k, v in ei.items() if k != "g"}; g = ei["g"]
    a, w = gen_interval(["quiet2_N150000", "quiet2_N200000"])
    res["interval"]["sampled_mean"] = float(np.average(a, weights=w)); res["interval"]["sampled_median"] = float(np.median(a)); res["interval"]["sampled_n"] = int(len(a))
    res["growth"] = {}
    for nm, (t0, t1) in (("qgrowth_N260000", (10, 40)), ("qgrowth_N300000", (5, 20))):
        rg = r_by_gen(nm); Rs = boot([r["R_eff"] for r in load(nm) if r.get("t_strike") is not None])
        meas = growth_window(nm, t0, t1)
        res["growth"][nm] = dict(window=[t0, t1], measured=meas, doubling_yr=float(np.log(2) / meas[0]) if meas[0] > 0 else None,
                                 R_strike=Rs, R_later=rg.get("later"), EL_strike=euler_lotka(Rs[0], g), EL_later=euler_lotka(rg.get("later", np.nan), g),
                                 R_implied=float(1.0 / np.sum(np.asarray(g) * np.exp(-meas[0] * (np.arange(len(g)) + 0.5)))))
    json.dump(res, open("results/lineage.json", "w"), indent=1, default=float)
    print(json.dumps(res, indent=1, default=float))
