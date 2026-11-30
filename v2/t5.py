import exp, time, numpy as np
name, p, _ = exp.B["gov"][2]
t0 = time.time(); r = exp.one((p, 1)); g = r["gov"]
print(name, round(time.time()-t0), "run", r["runaway"], "cat", r["cat_post"], "hold%", g["hold"]/g["n"], "post%", g["post"]/g["n"], "Rhat mean", g["Rhat"]/g["n"], "max", g["Rmax"])
print("NA", [int(x/1000) for x in r["Y"]["NA"]][::3]); print("F ", [int(x) for x in r["Y"]["f107"]][::3]); print("ND", [int(x) for x in r["Y"]["ND"]][::3])
