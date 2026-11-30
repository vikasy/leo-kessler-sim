import time, numpy as np, kessler_sim2 as ks
for N in (10000, 100000):
    cfg = ks.Cfg(); cfg.dt=10*86400.0; cfg.shells = [ks.Shell(550, 551, 53, N)]
    t0 = time.time(); r = ks.run(cfg, 1); a = r["acc"]; Y = r["Y"]
    print(f"N={N} time={time.time()-t0:.1f}s r_BB={a['r_BB']:.3e} r_BD={a['r_BD']:.3e} r_DB={a['r_DB']:.3e} R={a['R_eff']:.3e} tau_der={a['tau_der']:.2f} "
          f"nder={a['n_der']:.0f} cat_post={a['cat_post']} kill_post={a['kill_post']} Ecat={a['E_cat_tot']:.3f} runaway={a['runaway']} fragg1={a['frag_g1']}")
    print("  ND", Y["ND"][::6].astype(int), "\n  NF", Y["NF"][::6].astype(int), "\n  NS", Y["NS"][::6].astype(int), "\n  F107", Y["f107"][::6].astype(int))
    print("  dv/yr", Y["dv"][20:31].mean().round(2), "man/sat/yr", Y["man"][20:31].mean().round(1), "NT", Y["NT"][30])
    print("  chan_exp", {k: float(f"{v:.3g}") for k, v in a["chan_exp"].items()})
    print("  chan_cnt", a["chan_cnt"])
