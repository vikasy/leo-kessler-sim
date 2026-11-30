import json, glob, os, numpy as np
rng = np.random.default_rng(7)
def load(name):
    fn = f"results/{name}.json"
    return json.load(open(fn))["runs"] if os.path.exists(fn) else []
def ci(x, f=np.mean, n=4000):
    x = np.asarray(x, float)
    if len(x) < 2: return (float(f(x)) if len(x) else np.nan, np.nan, np.nan)
    b = [f(rng.choice(x, len(x))) for _ in range(n)]
    return float(f(x)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))
def summ(name, post_years=45.0):
    R = load(name)
    if not R: return None
    g = lambda k: [r[k] for r in R]
    d = dict(n=len(R), R_eff=ci(g("R_eff")), r_BB=ci(g("r_BB")), r_BD=ci(g("r_BD")), r_DB=ci(g("r_DB")),
             runaway=sum(r["runaway"] is not None for r in R), t_run=[r["runaway"] for r in R if r["runaway"] is not None],
             cat_yr=ci([r["cat_post"] / post_years for r in R]), kill_yr=ci([r["kill_post"] / post_years for r in R]),
             ecat_yr=ci([r["E_cat_tot"] / post_years for r in R]), tau=ci([r["tau_der"] for r in R]),
             ND=ci([np.mean(r["Y"]["ND"][15:]) for r in R]), dv=ci([np.mean(r["Y"]["dv"][15:]) for r in R]),
             man=ci([np.mean(r["Y"]["man"][15:]) for r in R]))
    ch = {}
    for r in R:
        for k, v in r["chan_exp"].items(): ch[k] = ch.get(k, 0) + v / len(R) / post_years
    d["chan_yr"] = ch
    return d
if __name__ == "__main__":
    out = {}
    for fn in sorted(glob.glob("results/*.json")):
        nm = os.path.basename(fn)[:-5]
        if nm in ("validate", "summary", "fit", "nums"): continue
        d0 = json.load(open(fn))
        if not (isinstance(d0, dict) and "runs" in d0): continue
        py = 40.0 if nm.startswith("sm_") else (100.0 if nm == "legend" else 45.0)
        out[nm] = summ(nm, py)
    json.dump(out, open("results/summary.json", "w"), indent=1)
    for k, d in out.items():
        print(f"{k:24s} n={d['n']:2d} R={d['R_eff'][0]:.3g} [{d['R_eff'][1]:.3g},{d['R_eff'][2]:.3g}] bb={d['r_BB'][0]:.2g} bd={d['r_BD'][0]:.3g} db={d['r_DB'][0]:.2g} run={d['runaway']} cat/yr={d['cat_yr'][0]:.2f} kill/yr={d['kill_yr'][0]:.0f} ND={d['ND'][0]:.0f} tau={d['tau'][0]:.2f}")
