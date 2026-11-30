import exp, numpy as np
name, p, _ = [b for b in exp.B["starmind"] if b[0] == "sm_phase1_hirel_bus"][0]
p = dict(p); p["spinup"] = 0.0
r = exp.one((p, 3))
print("runaway", r["runaway"], "cat_post", r["cat_post"], "kill", r["kill_post"], "nder", r["n_der"])
print({k: float(f"{v:.3g}") for k, v in r["chan_exp"].items()}); print(r["chan_cnt"])
Y = r["Y"]
for k in ("NA", "NT", "ND", "NF", "NS", "cat", "kill"): print(k, [int(x) for x in Y[k][:12]])
