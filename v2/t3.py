import time, exp
for N in (50000, 150000):
    t0=time.time(); r = exp.one((dict(N=N, max_frag=150000), 1)); print(N, round(time.time()-t0), r["runaway"], r["cat_post"], r["kill_post"], round(r["R_eff"],3))
