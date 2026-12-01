#!/usr/bin/env python3
"""Experiment driver: named cases -> results/<case>.json (resumable, 2 workers)."""
import sys, json, os, time, numpy as np, kessler_sim2 as ks
from concurrent.futures import ProcessPoolExecutor

def starmind(scale_to=None, groups=(0, 1, 2, 3, 4, 5), sat=ks.DATACENTER, bgfleet=False):
    G = [(550, 568, 29.0, 99900, 10), (565, 585, 97.7, 99980, 10), (686, 718, 30.0, 249750, 25),
         (707, 744, 97.2, 244860, 22), (946, 978, 30.0, 249750, 25), (967, 1002, 99.4, 253880, 22)]
    tot = sum(G[g][3] for g in groups); f = 1.0 if scale_to is None else scale_to / tot
    sh = [ks.Shell(G[g][0], G[g][1], G[g][2], round(G[g][3] * f), sat, f"G{g+1}") for g in groups]
    if bgfleet:     # existing Starlink fleet (V2 Mini class), present from the start and held constant
        v2 = ks.V2MINI(1.2)
        sh += [ks.Shell(480, 485, 53.0, 4400, v2, "SL480", ramp=False), ks.Shell(535, 560, 53.0, 2600, v2, "SL53", ramp=False),
               ks.Shell(535, 560, 43.0, 2500, v2, "SL43", ramp=False)]
    return sh

def make_cfg(p):
    cfg = ks.Cfg(); cfg.dt = 10 * 86400.0
    sat = ks.STARLINK
    if p.get("sat") == "dc":
        sat = ks.SatType("datacenter", mass=2800.0, r_bus=2.6, r_env=p.get("r_env", 17.8), a_act=100.0, a_der=500.0)
    elif p.get("sat") == "v2mini":
        sat = ks.V2MINI(p.get("r_bus", 1.2))
    elif "darea" in p or "r_bus" in p:
        sat = ks.SatType(mass=260.0, a_der=p.get("darea", 12.5), r_bus=p.get("r_bus", 2.0), r_env=p.get("r_bus", 2.0))
    if "starmind" in p:
        cfg.shells = starmind(p["starmind"].get("scale"), tuple(p["starmind"]["groups"]), sat, p["starmind"].get("bg", False))
    else:
        # a shell is a 5 km altitude band (550-555 km), aligned with the 5 km bins; see the bin-width study
        h = p.get("h", 550.0); cfg.shells = [ks.Shell(h, h + p.get("thick", 5.0), p.get("inc", 53.0), p.get("N", 0), sat)]
    for k, v in p.items():
        if k in ("N", "h", "inc", "thick", "sat", "starmind", "darea", "r_env", "r_bus", "gov"):
            continue
        if k == "dt_d": cfg.dt = v * 86400.0
        elif k == "bin_km": cfg.bin_w = v * 1e3
        elif k == "cyc_amp": cfg.cyc_amp = tuple(v)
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
    def js(v):
        if isinstance(v, (np.floating, np.integer)): return float(v)
        if isinstance(v, (list, tuple)): return [js(x) for x in v]
        if isinstance(v, np.ndarray): return [js(x) for x in v.tolist()]
        if isinstance(v, dict): return {kk: js(vv) for kk, vv in v.items()}
        return v
    out = {k: js(v) for k, v in a.items()}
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
V20 = dict(am_model="simple", mc="scale", v_mode="fixed")
B["ladder"] = [("lad_v20", dict(N=100000, **V20), 8), ("lad_am", dict(N=100000, mc="scale", v_mode="fixed"), 8),
               ("lad_mc", dict(N=100000, v_mode="fixed"), 8)]
B["locate"] = [(f"scan550_N{N}", dict(N=N), 4) for N in (150000, 200000, 250000, 300000, 400000)]
B["scan"] = [(f"scan550_N{N}", dict(N=N), 8) for N in (1000, 3000, 10000, 20000, 30000, 50000, 70000, 100000, 120000, 200000, 250000)]
B["scan30"] = [(f"scan550_N{N}", dict(N=N), 30) for N in (160000, 140000, 180000, 130000, 120000)]
B["big"] = [("scan550_N1000000", dict(N=1000000), 3)]
base = dict(N=100000)
B["ops"] = [(f"ops_{k}", dict(base, **v), 5) for k, v in dict(
    eta90=dict(eta=0.90), eta999=dict(eta=0.999), eta0=dict(eta=0.0), pmd85=dict(pmd=0.85), pmd99=dict(pmd=0.99),
    fail02=dict(fail=0.002), fail2=dict(fail=0.02), tcat7=dict(tau_cat=7.0), tcat90=dict(tau_cat=90.0), tcat0=dict(tau_cat=0.001),
    darea6=dict(darea=6.25), darea25=dict(darea=25.0), bg0=dict(bg_scale=0.0), bg3=dict(bg_scale=3.0), noej=dict(ejecta=False),
    sbm2=dict(sbm_scale=2.0), F70=dict(solar="static", f107_static=70.0), F110=dict(solar="static", f107_static=110.0),
    F123=dict(solar="static", f107_static=123.0), F150=dict(solar="static", f107_static=150.0), F200=dict(solar="static", f107_static=200.0),
    weak=dict(cyc_amp=[30.0, 80.0]), secular=dict(rho_trend=-0.003), vfixed=dict(v_mode="fixed"), amsimple=dict(am_model="simple"),
    mcscale=dict(mc="scale"), pk03=dict(p_kill=0.3), pk01=dict(p_kill=0.1),
    rbus1=dict(r_bus=1.0), pess=dict(eta=0.90, pmd=0.85, fail=0.02), excel=dict(eta=0.999, pmd=0.99, fail=0.002), notransit=dict(transit=False)).items()]
B["num"] = [(f"num_{k}", dict(base, **v), 5) for k, v in dict(dt5=dict(dt_d=5.0), dt2=dict(dt_d=2.5), bin2=dict(bin_km=2.5), bin1=dict(bin_km=1.25),
    bin10=dict(bin_km=10.0), sp100=dict(n_small_super=100), sp800=dict(n_small_super=800), ej1=dict(ej_every=1), ej6=dict(ej_every=6),
    thick10=dict(thick=10.0), thick20=dict(thick=20.0)).items()]
B["alt"] = [(f"alt_h{h}_N{N}", dict(N=N, h=float(h)), 4) for h in (450, 500, 600, 700) for N in (30000, 100000, 300000)]
B["alt2"] = [("alt_h600_N60000", dict(N=60000, h=600.0), 4), ("alt_h700_N10000", dict(N=10000, h=700.0), 4), ("alt_h500_N200000", dict(N=200000, h=500.0), 4)]
B["noej"] = [(f"noej_N{N}", dict(N=N, ejecta=False), 6) for N in (150000, 200000, 250000, 300000)]
B["rb1"] = [(f"rb1_N{N}", dict(N=N, r_bus=1.0), 5) for N in (300000, 500000, 600000, 700000)]
B["v2"] = ([(f"v2r08_N{N}", dict(N=N, sat="v2mini", r_bus=0.8), 6) for N in (150000, 200000, 250000, 400000)] +
           [(f"v2r12_N{N}", dict(N=N, sat="v2mini", r_bus=1.2), 6) for N in (100000, 150000, 200000, 300000)] +
           [(f"v2r19_N{N}", dict(N=N, sat="v2mini", r_bus=1.9), 6) for N in (50000, 75000, 100000, 150000)])
Q = dict(solar="static", f107_static=123.0, bg_scale=0.0, transit=False)
B["qprobe"] = [(f"quiet_N{N}", dict(Q, N=N), 4) for N in (100000, 150000, 200000)]
B["quiet"] = [(f"quiet_N{N}", dict(Q, N=N), 40) for N in (150000, 200000)]                 # lineage / progeny test
B["quiet2"] = [(f"quiet2_N{N}", dict(Q, N=N), 40) for N in (150000, 200000)]          # per-generation offspring
B["growth"] = [(f"qgrowth_N{N}", dict(Q, N=N, years=70.0), 6) for N in (260000, 300000, 340000)]   # Euler-Lotka test
ramp = [(0.0, 0.0), (3.0, 0.0), (5.0, 0.1), (8.0, 0.5), (10.0, 1.0)]       # t=0 is Nov 2030; FCC milestones 2033/35/38/40
sm = dict(sat="dc", strike_year=None, spinup=10.0, years=50.0, ramp=ramp, life=5.0)   # 5-year operational lifetime: SpaceX Schedule S
OPS = (("fccmin", dict(pmd=0.95, fail=0.005)), ("hirel", dict(pmd=0.99, fail=0.001)))
XS = (("env", 17.8), ("bus", 2.6))
B["starmind"] = []
for ops, ov in OPS:
    for xs, re in XS:
        B["starmind"].append((f"sm_phase1_{ops}_{xs}", dict(sm, starmind=dict(groups=[0, 1], bg=True), r_env=re, **ov), 6))
        B["starmind"].append((f"sm_full_{ops}_{xs}", dict(sm, starmind=dict(groups=[0, 1, 2, 3, 4, 5], scale=1e6, bg=True), r_env=re, **ov), 6))
B["starmind_nobg"] = [(f"smnb_phase1_{ops}_{xs}", dict(sm, starmind=dict(groups=[0, 1]), r_env=re, **ov), 5) for ops, ov in OPS for xs, re in XS]
B["starmind_noej"] = []
for ops, ov in OPS:
    for xs, re in XS:
        B["starmind_noej"].append((f"smne_phase1_{ops}_{xs}", dict(sm, starmind=dict(groups=[0, 1], bg=True), r_env=re, ejecta=False, **ov), 5))
B["smpk"] = []
for sc, gr in (("phase1", dict(groups=[0, 1], bg=True)), ("full", dict(groups=[0, 1, 2, 3, 4, 5], scale=1e6, bg=True))):
    B["smpk"].append((f"smpk_{sc}_hirel_bus", dict(sm, starmind=gr, r_env=2.6, pmd=0.99, fail=0.001, p_kill=0.1), 5))
    B["smpk"].append((f"smpk_{sc}_fccmin_env", dict(sm, starmind=gr, r_env=17.8, pmd=0.95, fail=0.005, p_kill=0.1), 5))
# design envelope: fixed totals in the two cleared groups, existing fleet present, a strike in year 20 measures R
smc = dict(sm, strike_year=20.0, strike_shell=0)
B["smcap"] = [(f"smcap_{tot}_{ops}_{xs}", dict(smc, starmind=dict(groups=[0, 1], scale=tot, bg=True), r_env=re, **ov), 5)
              for tot in (5000, 10000, 20000, 30000, 40000, 50000, 70000, 100000) for ops, ov in OPS for xs, re in XS]
GB = dict(hold=True, posture=True)
B["gov"] = ([(f"gov_{g}_N{N}", dict(N=N, gov=gv), 6) for N in (150000, 200000) for g, gv in (("hold", dict(hold=True)), ("post", dict(posture=True)), ("both", GB))] +
            [(f"gov_both_N{N}", dict(N=N, gov=GB), 6) for N in (100000, 250000, 300000)] +
            [(f"gov_const_N{N}", dict(N=N, gov=dict(GB, tau_mode="const")), 6) for N in (150000, 200000)] +
            [(f"gov_fleet_N{N}", dict(N=N, gov=dict(GB, tau_mode="fleet", noise=0.05)), 6) for N in (150000, 200000)] +
            [("gov_fleet20_N200000", dict(N=200000, gov=dict(GB, tau_mode="fleet", noise=0.20)), 6)])
B["legend"] = [("legend", dict(legacy=dict(n_intact=2500, n_frag=7000), years=100.0, dt_d=10.0), 6)]
B["kam"] = [(f"kam_N{N}", dict(N=N, eta=0.0, p_kill=0.0, fail=0.0, pmd=1.0, ejecta=False, transit=False), 24) for N in (2000, 5000, 10000, 20000, 40000)]
B["kamstat"] = [(f"kamstat_N{N}", dict(N=N, eta=0.0, p_kill=0.0, fail=0.0, pmd=1.0, ejecta=False, transit=False, solar="static", f107_static=130.0), 24) for N in (5000, 10000, 20000)]
B["kam2"] = [(f"kamfull_N{N}", dict(N=N, eta=0.0), 6) for N in (2000, 5000, 10000, 15000, 25000)]
B["crash"] = [("crash_3620", dict(N=3620, thick=30.0, eta=0.0, strike_year=None, transit=False), 4)]
if __name__ == "__main__":
    with ProcessPoolExecutor(int(os.environ.get("NW", "2"))) as ex:
        ALL = {name: (p, seeds) for bb in B.values() for name, p, seeds in bb}
        skip = set(os.environ.get("SKIP", "").split(","))
        for b in sys.argv[1:]:
            todo = [(b[5:], *ALL[b[5:]])] if b.startswith("case:") else B[b]
            for name, p, seeds in todo:
                if name in skip:
                    continue
                run_case(name, p, seeds, ex)
