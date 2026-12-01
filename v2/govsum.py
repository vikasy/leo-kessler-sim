import json, numpy as np
from analyze import load
out = {}
for g in ("hold", "post", "both", "const", "fleet", "fleet20"):
    for N in (100000, 150000, 200000, 250000, 300000):
        R = load(f"gov_{g}_N{N}")
        if not R: continue
        na = [np.array([x for x in r["Y"]["NA"][15:] if x > 0]) for r in R]
        out[f"{g}_{N}"] = dict(n=len(R), collapse=sum(r["runaway"] is not None for r in R), R=float(np.mean([r["R_eff"] for r in R])), cat=float(np.mean([r["cat_post"] / 45 for r in R if r["runaway"] is None] or [np.nan])),
            kill=float(np.mean([r["kill_post"] / 45 for r in R])), NA_mean=float(np.mean([a.mean() for a in na])), NA_min=float(np.mean([a.min() for a in na])), NA_max=float(np.mean([a.max() for a in na])),
            hold=float(np.mean([r["gov"]["hold"] / r["gov"]["n"] for r in R])), post=float(np.mean([r["gov"]["post"] / r["gov"]["n"] for r in R])))
        o = out[f"{g}_{N}"]; print(f"{g:5s} N={N:6d} collapse {o['collapse']}/{o['n']} R={o['R']:.2f} cat/yr={o['cat']:.2f} kill%={100*o['kill']/o['NA_mean']:.2f} meanN={o['NA_mean']:.0f} min={o['NA_min']:.0f} max={o['NA_max']:.0f} hold={o['hold']:.2f} post={o['post']:.2f}")
S = json.load(open("results/summary.json"))
for N in (100000, 120000, 140000, 160000, 180000, 200000):
    d = S[f"scan550_N{N}"]; print("ungoverned", N, "collapse", d["runaway"], "/", d["n"], "R", round(d["R_eff"][0], 2), "cat/yr", round(d["cat_yr"][0], 2))
json.dump(out, open("results/govsum.json", "w"), indent=1)
