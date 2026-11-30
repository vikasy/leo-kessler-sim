#!/usr/bin/env python3
"""Experiment driver: named cases -> results/<case>.json (resumable, 2 workers)."""
import sys, json, os, time, numpy as np, kessler_sim2 as ks
from concurrent.futures import ProcessPoolExecutor

def starmind(scale_to=None, groups=(0, 1, 2, 3, 4, 5), sat=ks.DATACENTER):
    G = [(550, 568, 29.0, 99900, 10), (565, 585, 97.7, 99980, 10), (686, 718, 30.0, 249750, 25),
         (707, 744, 97.2, 244860, 22), (946, 978, 30.0, 249750, 25), (967, 1002, 99.4, 253880, 22)]
    tot = sum(G[g][3] for g in groups); f = 1.0 if scale_to is None else scale_to / tot
    return [ks.Shell(G[g][0], G[g][1], G[g][2], round(G[g][3] * f), sat, f"G{g+1}") for g in groups]

def make_cfg(p):
    cfg = ks.Cfg(); cfg.dt = 10 * 86400.0
    sat = ks.STARLINK
    if p.get("sat") == "dc":
        sat = ks.SatType("datacenter", mass=2800.0, r_bus=2.6, r_env=p.get("r_env", 17.8), a_act=100.0, a_der=500.0)
    if "darea" in p or "r_bus" in p:
        sat = ks.SatType(mass=260.0, a_der=p.get("darea", 12.5), r_bus=p.get("r_bus", 2.0), r_env=p.get("r_bus", 2.0))
    if "starmind" in p:
        cfg.shells = starmind(p["starmind"].get("scale"), tuple(p["starmind"]["groups"]), sat)
    else:
        h = p.get("h", 550.0); cfg.shells = [ks.Shell(h, h + p.get("thick", 1.0), p.get("inc", 53.0), p.get("N", 0), sat)]
    for k, v in p.items():
        if k in ("N", "h", "inc", "thick", "sat", "starmind", "darea", "r_env", "r_bus", "gov"):
            continue
        if k == "dt_d": cfg.dt = v * 86400.0
        elif k == "bin_km": cfg.bin_w = v * 1e3
        elif k == "legacy": cfg.legacy = v; cfg.shells = [ks.Shell(800, 801, 80, 0, ks.SatType(mass=900.0, r_bus=1.8, r_env=1.8))]; cfg.strike_year = None; cfg.spinup = 0.0; cfg.bg_scale = 0.0
        else: setattr(cfg, k, v)
    if "gov" in p:
        RJ = json.load(open("results/reduced.json")); V = json.load(open("results/validate.json"))
        Fs = [70, 90, 110, 150, 200]
        cfg.gov = dict(P=RJ["P"], tauF=[Fs, [V["derelict_550"][str(F)] for F in Fs]], tau0=2.3, R_hi=0.25, R_lo=0.20, s_post=0.25, **p["gov"])
    return cfg

def one(args):
    p, seed = args
    t0 = time.time(); r = ks.run(make_cfg(p), 1000 + seed); a = r["acc"]
    out = {k: (v if not isinstance(v, (np.floating, np.integer)) else float(v)) for k, v in a.items()}
    if isinstance(out.get("gov"), dict): out["gov"] = {k: float(v) for k, v in out["gov"].items()}
    out["Y"] = {k: [float(x) for x in v] for k, v in r["Y"].items()}; out["seed"] = seed; out["sec"] = time.time() - t0
    return out

def run_case(name, p, seeds, ex):
    fn = f"results/{name}.json"
    done = json.load(open(fn)) if os.path.exists(fn) else {"p": p, "runs": []}
    have = {r["seed"] for r in done["runs"]}
    todo = [(p, s) for s in range(seeds) if s not in have]
    for r in ex.map(one, todo):
        done["runs"].append(r); json.dump(done, open(fn, "w"))
    R = np.array([r["R_eff"] for r in done["runs"]]); ra = sum(r["runaway"] is not None for r in done["runs"])
    print(f"{name}: n={len(R)} R_eff={R.mean():.3e} +- {R.std(ddof=1)/np.sqrt(len(R)) if len(R)>1 else 0:.1e} runaway={ra} cat/yr={np.mean([r['cat_post'] for r in done['runs']])/45:.2f} sec={np.mean([r['sec'] for r in done['runs']]):.0f}", flush=True)

B = {}
B["scan"] = [(f"scan550_N{N}", dict(N=N, max_frag=150000), 8) for N in (1000, 3000, 10000, 20000, 30000, 50000, 70000, 100000, 150000, 200000)]
B["scan2"] = [(f"scan550_N{N}", dict(N=N, max_frag=150000), 8) for N in (60000, 80000, 90000, 120000)]
B["nostrike"] = [(f"nostrike_N{N}", dict(N=N, strike_year=None), 8) for N in (50000, 100000)]
base = dict(N=50000)
B["ops"] = [(f"ops_{k}", dict(base, **v), 5) for k, v in dict(
    eta90=dict(eta=0.90), eta999=dict(eta=0.999), eta0=dict(eta=0.0), pmd85=dict(pmd=0.85), pmd99=dict(pmd=0.99),
    fail02=dict(fail=0.002), fail2=dict(fail=0.02), tcat7=dict(tau_cat=7.0), tcat90=dict(tau_cat=90.0), tcat0=dict(tau_cat=0.001),
    darea6=dict(darea=6.25), darea25=dict(darea=25.0), bg0=dict(bg_scale=0.0), bg3=dict(bg_scale=3.0), noej=dict(ejecta=False),
    sbm2=dict(sbm_scale=2.0), F70=dict(solar="static", f107_static=70.0), F110=dict(solar="static", f107_static=110.0),
    F150=dict(solar="static", f107_static=150.0), F200=dict(solar="static", f107_static=200.0),
    rbus1=dict(r_bus=1.0), pess=dict(eta=0.90, pmd=0.85, fail=0.02), excel=dict(eta=0.999, pmd=0.99, fail=0.002), notransit=dict(transit=False)).items()]
B["num"] = [(f"num_{k}", dict(base, **v), 5) for k, v in dict(dt5=dict(dt_d=5.0), dt2=dict(dt_d=2.5), bin2=dict(bin_km=2.5), bin10=dict(bin_km=10.0),
    sp100=dict(n_small_super=100), sp800=dict(n_small_super=800), ej1=dict(ej_every=1), ej6=dict(ej_every=6), thick20=dict(thick=20.0)).items()]
B["alt"] = [(f"alt_h{h}_N{N}", dict(N=N, h=float(h), max_frag=150000), 4) for h in (450, 500, 600, 700) for N in (10000, 30000, 100000)]
B["big"] = [(f"scan550_N{N}", dict(N=N, max_frag=150000), 3) for N in (1000000,)]
ramp = [(0.0, 0.0), (3.0, 0.0), (5.0, 0.1), (8.0, 0.5), (10.0, 1.0)]       # t=0 is Nov 2030; FCC milestones 2033/35/38/40
sm = dict(sat="dc", strike_year=None, spinup=10.0, years=50.0, max_frag=300000, ramp=ramp, life=5.0)   # 5-year operational lifetime: SpaceX Schedule S
B["starmind"] = []
for ops, ov in (("fccmin", dict(pmd=0.95, fail=0.005)), ("hirel", dict(pmd=0.99, fail=0.001))):
    for xs, re in (("env", 17.8), ("bus", 2.6)):
        B["starmind"].append((f"sm_phase1_{ops}_{xs}", dict(sm, starmind=dict(groups=[0, 1]), r_env=re, **ov), 6))
        B["starmind"].append((f"sm_full_{ops}_{xs}", dict(sm, starmind=dict(groups=[0, 1, 2, 3, 4, 5], scale=1e6), r_env=re, **ov), 6))
B["noej"] = [(f"noej_N{N}", dict(N=N, ejecta=False, max_frag=150000), 6) for N in (100000, 150000, 200000, 300000)]
for ops, ov in (("fccmin", dict(pmd=0.95, fail=0.005)), ("hirel", dict(pmd=0.99, fail=0.001))):
    for xs, re in (("env", 17.8), ("bus", 2.6)):
        B.setdefault("starmind_noej", []).append((f"smne_phase1_{ops}_{xs}", dict(sm, starmind=dict(groups=[0, 1]), r_env=re, ejecta=False, **ov), 5))
        B["starmind_noej"].append((f"smne_full_{ops}_{xs}", dict(sm, starmind=dict(groups=[0, 1, 2, 3, 4, 5], scale=1e6), r_env=re, ejecta=False, **ov), 5))
B["smpk"] = []
for sc, gr in (("phase1", dict(groups=[0, 1])), ("full", dict(groups=[0, 1, 2, 3, 4, 5], scale=1e6))):
    B["smpk"].append((f"smpk_{sc}_hirel_bus", dict(sm, starmind=gr, r_env=2.6, pmd=0.99, fail=0.001, p_kill=0.1), 5))
    B["smpk"].append((f"smpk_{sc}_hirel_bus_noej", dict(sm, starmind=gr, r_env=2.6, pmd=0.99, fail=0.001, p_kill=0.1, ejecta=False), 5))
    B["smpk"].append((f"smpk_{sc}_fccmin_env", dict(sm, starmind=gr, r_env=17.8, pmd=0.95, fail=0.005, p_kill=0.1), 5))
B["pk"] = [("ops_pk03", dict(N=50000, p_kill=0.3), 5), ("ops_pk01", dict(N=50000, p_kill=0.1), 5)]
B["rb1"] = [(f"rb1_N{N}", dict(N=N, r_bus=1.0, max_frag=150000), 5) for N in (100000, 150000, 200000, 300000)]
B["rb1b"] = [(f"rb1_N{N}", dict(N=N, r_bus=1.0, max_frag=150000), 5) for N in (400000, 500000, 700000)]
B["smcap"] = []
for tot in (20000, 30000, 40000, 50000, 100000):
    B["smcap"].append((f"smcap_{tot}_fccmin_env", dict(sm, starmind=dict(groups=[0, 1], scale=tot), r_env=17.8, pmd=0.95, fail=0.005), 5))
    B["smcap"].append((f"smcap_{tot}_hirel_bus", dict(sm, starmind=dict(groups=[0, 1], scale=tot), r_env=2.6, pmd=0.99, fail=0.001), 5))
    B["smcap"].append((f"smcap_{tot}_hirel_env", dict(sm, starmind=dict(groups=[0, 1], scale=tot), r_env=17.8, pmd=0.99, fail=0.001), 5))
B["smcap2"] = []
for tot in (5000, 10000):
    B["smcap2"].append((f"smcap_{tot}_hirel_env", dict(sm, starmind=dict(groups=[0, 1], scale=tot), r_env=17.8, pmd=0.99, fail=0.001), 5))
    B["smcap2"].append((f"smcap_{tot}_fccmin_env", dict(sm, starmind=dict(groups=[0, 1], scale=tot), r_env=17.8, pmd=0.95, fail=0.005), 5))
for tot in (5000, 10000, 20000, 30000):
    B["smcap2"].append((f"smcap_{tot}_fccmin_bus", dict(sm, starmind=dict(groups=[0, 1], scale=tot), r_env=2.6, pmd=0.95, fail=0.005), 5))
B["smcap3"] = [(f"smcap_{tot}_hirel_bus", dict(sm, starmind=dict(groups=[0, 1], scale=tot), r_env=2.6, pmd=0.99, fail=0.001), 5) for tot in (5000, 10000)] + \
              [(f"smcap_{tot}_fccmin_bus", dict(sm, starmind=dict(groups=[0, 1], scale=tot), r_env=2.6, pmd=0.95, fail=0.005), 5) for tot in (40000, 50000, 100000)]
B["gov"] = [(f"gov_{g}_N{N}", dict(N=N, max_frag=150000, gov=gv), 6) for N in (100000, 150000) for g, gv in (("hold", dict(hold=True)), ("post", dict(posture=True)), ("both", dict(hold=True, posture=True)))]
B["gov2"] = [(f"gov_both_N{N}", dict(N=N, max_frag=150000, gov=dict(hold=True, posture=True)), 6) for N in (200000, 300000)] + [("gov_both_N80000", dict(N=80000, gov=dict(hold=True, posture=True)), 6)]
B["legend"] = [("legend", dict(legacy=dict(n_intact=2500, n_frag=7000), years=100.0, dt_d=10.0), 6)]

B["gov3"] = [(f"gov_const_N{N}", dict(N=N, max_frag=150000, gov=dict(hold=True, posture=True, tau_mode="const")), 6) for N in (100000, 150000)] + \
            [(f"gov_fleet_N{N}", dict(N=N, max_frag=150000, gov=dict(hold=True, posture=True, tau_mode="fleet", noise=0.05)), 6) for N in (100000, 150000)] + \
            [(f"gov_fleet20_N150000", dict(N=150000, max_frag=150000, gov=dict(hold=True, posture=True, tau_mode="fleet", noise=0.20)), 6)]
B["kam"] = [(f"kam_N{N}", dict(N=N, eta=0.0, p_kill=0.0, fail=0.0, pmd=1.0, ejecta=False, transit=False), 24) for N in (2000, 5000, 10000, 20000)]
B["kamstat"] = [(f"kamstat_N{N}", dict(N=N, eta=0.0, p_kill=0.0, fail=0.0, pmd=1.0, ejecta=False, transit=False, solar="static", f107_static=130.0), 24) for N in (5000, 10000)]
B["kam2"] = [(f"kamfull_N{N}", dict(N=N, eta=0.0), 6) for N in (2000, 5000, 10000, 15000, 25000)]
B["crash"] = [("crash_3620", dict(N=3620, thick=30.0, eta=0.0, strike_year=None, transit=False), 4)]
if __name__ == "__main__":
    with ProcessPoolExecutor(2) as ex:
        for b in sys.argv[1:]:
            for name, p, seeds in B[b]:
                run_case(name, p, seeds, ex)
