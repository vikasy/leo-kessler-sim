import sys, time, numpy as np, kessler_sim2 as ks
from concurrent.futures import ProcessPoolExecutor
def one(N):
    cfg = ks.Cfg(); cfg.dt = 10*86400.0; cfg.shells = [ks.Shell(550, 551, 53, N)]
    t0 = time.time(); r = ks.run(cfg, 1); a = r["acc"]; Y = r["Y"]
    return (f"N={N} {time.time()-t0:.0f}s r_BB={a['r_BB']:.3e} r_BD={a['r_BD']:.3e} r_DB={a['r_DB']:.3e} R={a['R_eff']:.3e} tau={a['tau_der']:.2f} "
          f"cat_post={a['cat_post']} kill_post={a['kill_post']} nder={a['n_der']:.0f} run={a['runaway']} dv={Y['dv'][20:42].mean():.1f} man={Y['man'][20:42].mean():.1f}\n"
          f"   ND {Y['ND'][::6].astype(int)} NF {Y['NF'][::6].astype(int)}\n   exp " + str({k: float(f'{v:.3g}') for k, v in a['chan_exp'].items()}))
if __name__ == "__main__":
    hc = np.array([552.5e3, 802.5e3, 1000e3]); cfg = ks.Cfg(); n10, n1 = ks.bg_profile(hc, cfg); print("bg n10,n1 per km3", n10*1e9, n1*1e9)
    with ProcessPoolExecutor(2) as ex:
        for s in ex.map(one, [int(x) for x in sys.argv[1:]]): print(s, flush=True)
