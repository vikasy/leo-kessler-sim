"""Every number quoted in Part I (paper/p1nums.json) and its generated tables (paper/tables_auto.json)."""
import json, os, numpy as np, kessler_sim2 as ks
from analyze import load, ci
from kernel import khat

S = json.load(open("results/summary.json")); V = json.load(open("results/validate.json")); F = json.load(open("results/fit.json"))
B = json.load(open("results/bench.json")); L = json.load(open("results/lineage.json")); RJ = json.load(open("results/reduced.json"))
M = {}; T = {}


def sig(x, n=2):
    if x is None or not np.isfinite(x):
        return "n/a"
    if x == 0:
        return "0"
    e = int(np.floor(np.log10(abs(x))))
    if -3 <= e < 5:
        d = max(n - 1 - e, 0); return f"{x:,.{d}f}"
    m = x / 10 ** e; return f"{m:.{n-1}f}×10" + "^{" + str(e).replace("-", "−") + "}"


def rnd(x, to=1000):
    return f"{int(round(x / to) * to):,}"


def civ(t, n=2):
    return f"{sig(t[0], n)} ({sig(t[1], n)}–{sig(t[2], n)})"


def Rm(nm):
    return S[nm]["R_eff"][0]


def stopped(nm):
    d = S.get(nm); return (d["runaway"], d["n"]) if d else (None, None)


def cross(n0, r0, n1, r1):
    return float(np.exp(np.log(n0) + np.log(1 / r0) * np.log(n1 / n0) / np.log(r1 / r0)))


YR0 = 2030 + 11 / 12          # t = 0 is the start of December 2030
cal = lambda t: int(np.floor(YR0 + t))

# ---------------- model and validation
M.update(f107_mean=f"{V['f107_mean']:.0f}", f107_lo=f"{V['f107_p5_p95'][0]:.0f}", f107_hi=f"{V['f107_p5_p95'][1]:.0f}",
         tau70=f"{V['derelict_550']['70']:.1f}", tau110=f"{V['derelict_550']['110']:.1f}", tau150=f"{V['derelict_550']['150']:.1f}", tau200=f"{V['derelict_550']['200']:.1f}",
         kh_001=f"{V['frag_e']['0.01'][0]/V['frag_e']['0.01'][1]:.1f}", kh_003=f"{V['frag_e']['0.03'][0]/V['frag_e']['0.03'][1]:.0f}",
         k5353=f"{V['khat']['53-53']:.2f}", k2929=f"{V['khat']['29-29']:.2f}", k9797=f"{V['khat']['97.7-97.7']:.2f}", k2997=f"{V['khat']['29-97.7']:.2f}", k3097=f"{V['khat']['30-97.7']:.2f}",
         v2929=f"{V['vrel_kms']['29-29']:.1f}", v5353=f"{V['vrel_kms']['53-53']:.1f}", v9797=f"{V['vrel_kms']['97.7-97.7']:.1f}",
         dv70=f"{V['dv_550']['70']:.1f}", dv110=f"{V['dv_550']['110']:.1f}", dv200=f"{V['dv_550']['200']:.0f}",
         dc700_123=f"{V['dc_derelict_123']['700']:.1f}", dc700_110=f"{V['dc_derelict_F110']['700']:.1f}", dc960=f"{V['dc_derelict_F110']['960']:.0f}")
vs = lambda k: V["vrel_kms"][k] * 1e3
M.update(mcrit_sl=f"{8e4*260/vs('53-53')**2:.2f}", mcrit_dc29=f"{8e4*2800/vs('29-29')**2:.0f}", mcrit_dc97=f"{8e4*2800/vs('97.7-97.7')**2:.1f}",
         mcrit_sl10=f"{8e4*260/1e8:.2f}", mcrit_dc10=f"{8e4*2800/1e8:.1f}")
hc = np.array([552.5e3]); n10, n1 = ks.bg_profile(hc, ks.Cfg())
M.update(bg10_550=sig(n10[0] * 1e9), bg1_550=sig(n1[0] * 1e9))
# fragments of the 270 kg reference breakup
rng = np.random.default_rng(5); cfg = ks.Cfg(); kept, sm, amed, nl = [], [], [], []
for _ in range(300):
    o = ks.Pop(); ks.breakup(o, cfg, rng, 550e3, np.radians(53), 270.0, 1, 0.0, 8e4 * 260 / vs('53-53') ** 2)
    a = o.alive[:o.n]; fr = a & (o.cls[:o.n] == ks.FRAG); s_ = a & (o.cls[:o.n] == ks.SMALL)
    kept.append(fr.sum()); sm.append(o.w[:o.n][s_].sum()); amed.append(np.median(o.B[:o.n][fr] / 2.2)); nl.append((fr & o.cat[:o.n]).sum())
M.update(n_tr_sbm=f"{int(0.1*270**0.75*0.1**-1.71)}", n_tr_kept=f"{np.mean(kept):.0f}", n_small=rnd(np.mean(sm), 100), am_med=f"{np.mean(amed):.2f}", n_lethal=f"{np.mean(nl):.0f}")

# ---------------- scan
M.update(ncrit=rnd(F["Ncrit"]), ncrit_lo=rnd(F["Ncrit_lo"]), ncrit_hi=rnd(F["Ncrit_hi"]), alpha=sig(F["alpha"], 3), beta=sig(F["beta"], 3), ncrit_closed=rnd(F["Ncrit_closed"]))
al, be = F["alpha"], F["beta"]; M["n_r025"] = rnd((-al + np.sqrt(al * al + 4 * be * 0.25)) / (2 * be))
Ns = sorted(int(k.split("N")[1]) for k in S if k.startswith("scan550_N"))
ec = {n: S[f"scan550_N{n}"]["ecat_yr"][0] for n in Ns if S[f"scan550_N{n}"]["runaway"] == 0}
xs = np.array(sorted(ec)); ys = np.array([ec[n] for n in xs]); M["n_onecat"] = rnd(float(np.exp(np.interp(0.0, np.log(ys), np.log(xs)))))
M["n_tencat"] = rnd(float(np.exp(np.interp(np.log(0.1), np.log(ys), np.log(xs)))))
for n in (10000, 50000, 100000, 120000, 130000, 140000, 160000):
    d = S[f"scan550_N{n}"]; k = f"{n//1000}k"
    M[f"R_{k}"] = civ(d["R_eff"]); M[f"cat_{k}"] = sig(d["cat_yr"][0]); M[f"rbb_{k}"] = sig(d["r_BB"][0]); M[f"rbd_{k}"] = sig(d["r_BD"][0]); M[f"rdb_{k}"] = sig(d["r_DB"][0])
    M[f"kill_{k}"] = sig(100 * d["kill_yr"][0] / n); M[f"ind_{k}"] = f"{100*d['r_BD'][0]*d['r_DB'][0]/max(d['R_eff'][0],1e-9):.0f}"
    M[f"run_{k}"] = f"{d['runaway']} of {d['n']}"
for n in (120000, 130000, 140000, 160000):
    M[f"pgt1_{n//1000}k"] = f"{100*F['frac_gt1'][str(n)]:.0f}%"
for n in (180000, 200000, 250000):
    d = S[f"scan550_N{n}"]; M[f"run_{n//1000}k"] = f"{d['runaway']} of {d['n']}"
t200 = [r["runaway"] for r in load("scan550_N200000") if r["runaway"] is not None]; M["t_collapse_200"] = f"{min(t200):.0f} to {max(t200):.0f}"
pre = [r for r in load("scan550_N250000") if r["runaway"] is not None and r["runaway"] < 20]; M["pre_250"] = f"{len(pre)} of {len(load('scan550_N250000'))}"
M["mean_100k_cf"] = sig(al * 1e5 + be * 1e10); M["mean_130k_cf"] = sig(al * 1.3e5 + be * 1.3e5 ** 2)
rows = [["N (one shell)", "Seeds", "R (95% CI)", "Share of seeds with R > 1", "r_{BB}", "r_{BD}", "r_{DB}", "Catastrophic collisions / yr", "Disabled by debris, % of fleet / yr", "Runs stopped"]]
for n in Ns:
    d = S[f"scan550_N{n}"]; R_ = load(f"scan550_N{n}"); ok = [r for r in R_ if r["runaway"] is None]
    surv = d["runaway"] < d["n"]
    gt = f"{100*np.mean([r['R_eff'] > 1 for r in ok]):.0f}%" if ok else "–"
    rows.append([f"{n:,}", str(d["n"]), (civ(d["R_eff"]) + (" †" if d["runaway"] else "")) if surv and d["R_eff"][0] > 0 else "–",
                 gt, sig(d["r_BB"][0]) if surv else "–", sig(d["r_BD"][0]) if surv else "–", sig(d["r_DB"][0]) if surv else "–",
                 sig(d["cat_yr"][0]) if d["runaway"] == 0 else "–", sig(100 * d["kill_yr"][0] / n) if d["runaway"] == 0 else "–", f"{d['runaway']}/{d['n']}"])
T["t4"] = dict(widths=[950, 600, 1450, 900, 700, 750, 850, 1050, 1150, 960], rows=rows)

# ---------------- ladder (fragment model and encounter speed at 100,000)
M.update(lad_v20=sig(Rm("lad_v20")), lad_am=sig(Rm("lad_am")), lad_mc=sig(Rm("lad_mc")), lad_v21=sig(Rm("scan550_N100000")),
         ops_amsimple_R=sig(Rm("ops_amsimple")), ops_vfixed_R=sig(Rm("ops_vfixed")), ops_mcscale_R=sig(Rm("ops_mcscale")))

# ---------------- lineage and growth
q15, q20 = L["quiet2_N150000"], L["quiet2_N200000"]
M.update(qR150=civ(q15["R"]), qR200=civ(q20["R"]), qg2_150=sig(q15["gen2"]), qg2_200=sig(q20["gen2"]),
         qRg2_150=sig(q15["R_by_gen"]["2"]), qRg2_200=sig(q20["R_by_gen"]["2"]), qRl_150=sig(q15["R_by_gen"]["later"]), qRl_200=sig(q20["R_by_gen"]["later"]),
         qprog_150=civ(q15["progeny_meas"]), qprog_200=civ(q20["progeny_meas"]), qpred_150=sig(q15["progeny_pred"]), qpred_200=sig(q20["progeny_pred"]),
         qprogl_200=sig(q20["gen2"] / (1 - q20["R_by_gen"]["later"])), qalt_150=f"{q15['gen2_alt_mean_km']:.0f}", qalt_200=f"{q20['gen2_alt_mean_km']:.0f}",
         qout_150=f"{100*q15['gen2_outside_shell']:.0f}", qout_200=f"{100*q20['gen2_outside_shell']:.0f}", qn=str(q15["n"]))
I = L["interval"]; M.update(gi_mean=f"{I['mean']:.1f}", gi_direct=f"{I['mean_direct']:.1f}", gi_der=f"{I['mean_derelict']:.1f}", gi_share=f"{100*I['share_direct']:.0f}",
                            gi_samp_med=f"{I['sampled_median']:.1f}", gi_samp_mean=f"{I['sampled_mean']:.1f}")
G = L["growth"]
for nm, k in (("qgrowth_N260000", "260"), ("qgrowth_N300000", "300")):
    g = G[nm]
    M.update({f"gr_{k}": f"{g['measured'][0]:.3f}", f"gr_{k}_ci": f"{g['measured'][1]:.3f}–{g['measured'][2]:.3f}", f"dbl_{k}": f"{g['doubling_yr']:.0f}",
              f"Rimp_{k}": f"{g['R_implied']:.2f}", f"Rs_{k}": sig(g["R_strike"][0]), f"Rl_{k}": sig(g["R_later"]), f"els_{k}": f"{g['EL_strike']:.2f}",
              f"dbls_{k}": f"{np.log(2)/g['EL_strike']:.1f}"})
qR = {n: Rm(f"quiet2_N{n}") if f"quiet2_N{n}" in S else Rm(f"quiet_N{n}") for n in (150000, 200000)}
qR[100000] = Rm("quiet_N100000") if "quiet_N100000" in S else np.nan
qcross = cross(200000, qR[200000], 260000, G["qgrowth_N260000"]["R_strike"][0])
M["q_ncrit"] = rnd(qcross, 5000)
# effective R crosses 1 between 200k (later-generation R well below 1) and 260k (implied 1.13): interpolate implied R log-linearly with the quiet R at 200k scaled
reff200 = q20["R_by_gen"]["later"]; M["q_neff"] = rnd(cross(200000, reff200, 260000, G["qgrowth_N260000"]["R_implied"]), 5000)
T["tL"] = dict(widths=[3300, 1500, 1500, 1500, 1560], rows=[
    ["Quiet shell (fixed F10.7 = 123, no background, no transit)", "150,000", "200,000", "260,000", "300,000"],
    ["R from the in-shell strike (Eq. 3)", civ(q15["R"]), civ(q20["R"]), civ(G["qgrowth_N260000"]["R_strike"]), civ(G["qgrowth_N300000"]["R_strike"])],
    ["Sampled generation-2 breakups per strike", sig(q15["gen2"]), sig(q20["gen2"]), "–", "–"],
    ["Expected offspring per generation-2 and -3 breakup", sig(q15["R_by_gen"]["later"]), sig(q20["R_by_gen"]["later"]), sig(G["qgrowth_N260000"]["R_later"]), sig(G["qgrowth_N300000"]["R_later"])],
    ["Total sampled progeny per strike", civ(q15["progeny_meas"]), civ(q20["progeny_meas"]), "–", "–"],
    ["R/(1 − R) from the strike's R", sig(q15["progeny_pred"]), sig(q20["progeny_pred"]), "–", "–"],
    ["Growth rate of the catastrophic-collision rate, per yr", "stationary", "stationary", f"{G['qgrowth_N260000']['measured'][0]:.3f} ({G['qgrowth_N260000']['measured'][1]:.3f}–{G['qgrowth_N260000']['measured'][2]:.3f})", f"{G['qgrowth_N300000']['measured'][0]:.3f} ({G['qgrowth_N300000']['measured'][1]:.3f}–{G['qgrowth_N300000']['measured'][2]:.3f})"],
    ["Effective R implied by that growth (Euler–Lotka)", "< 1", "< 1", f"{G['qgrowth_N260000']['R_implied']:.2f}", f"{G['qgrowth_N300000']['R_implied']:.2f}"],
    ["Growth rate the strike's R would imply, per yr", "–", "–", f"{G['qgrowth_N260000']['EL_strike']:.2f}", f"{G['qgrowth_N300000']['EL_strike']:.2f}"]])

# ---------------- solar
base = S["scan550_N100000"]["R_eff"]
M.update(R_F70="collapse" if stopped("ops_F70")[0] else civ(S["ops_F70"]["R_eff"]), run_F70=f"{stopped('ops_F70')[0]} of {stopped('ops_F70')[1]}",
         R_F110=civ(S["ops_F110"]["R_eff"]), R_F123=civ(S["ops_F123"]["R_eff"]), R_F150=civ(S["ops_F150"]["R_eff"]), R_F200=civ(S["ops_F200"]["R_eff"]),
         jensen=f"{base[0]/Rm('ops_F123'):.1f}", R_weak=civ(S["ops_weak"]["R_eff"]), weak_ratio=f"{Rm('ops_weak')/base[0]:.1f}", run_weak=f"{stopped('ops_weak')[0]} of {stopped('ops_weak')[1]}",
         R_sec=civ(S["ops_secular"]["R_eff"]), sec_ratio=f"{Rm('ops_secular')/base[0]:.2f}",
         cap70=rnd(B["solar_swing"]["70"]["cap"]), cap200=rnd(B["solar_swing"]["200"]["cap"]), cap_ratio=f"{B['solar_swing']['ratio_200_70']:.0f}")
runs = []; lab = []
for n in (30000, 50000, 70000, 100000, 120000):
    for r in load(f"scan550_N{n}"):
        if r["runaway"] is None and r.get("f107_post5") is not None and r["R_eff"] > 0:
            runs.append(r); lab.append(n)
x = np.array([r["f107_post5"] for r in runs]); y = np.array([np.log(r["R_eff"] / Rm(f"scan550_N{n}")) for r, n in zip(runs, lab)])
M["phase_corr"] = f"{np.corrcoef(x, y)[0,1]:.2f}".replace("-", "−"); M["phase_n"] = str(len(runs))
lo = x < np.percentile(x, 25); hi = x > np.percentile(x, 75); M["phase_ratio"] = f"{np.exp(y[lo].mean() - y[hi].mean()):.0f}"

# ---------------- operations, one at a time (100,000 satellites)
lab = [("eta0", "Avoidance disabled (η = 0)"), ("eta90", "η = 90%"), ("eta999", "η = 99.9%"), ("pmd85", "Disposal success 85%"), ("pmd99", "Disposal success 99%"),
       ("fail2", "Failure rate 2%/yr"), ("fail02", "Failure rate 0.2%/yr"), ("tcat0", "Fragments tracked at once (τ_{cat} = 0)"), ("tcat7", "τ_{cat} = 7 d"), ("tcat90", "τ_{cat} = 90 d"),
       ("darea25", "Derelict drag area 25 m²"), ("darea6", "Derelict drag area 6.25 m²"), ("rbus1", "Lethal radius 1 m"), ("bg0", "No background flux"), ("bg3", "Background ×3"),
       ("noej", "No cratering ejecta"), ("pk03", "30% of small bus hits disable"), ("pk01", "10% of small bus hits disable"), ("sbm2", "Breakup fragment count ×2"), ("notransit", "No transit traffic"),
       ("vfixed", "Encounter speed fixed at 10 km/s"), ("amsimple", "Single-lognormal area-to-mass law"), ("mcscale", "Fragment masses scaled to the parent"),
       ("weak", "Weak solar cycles (maxima 98–148 sfu)"), ("secular", "Density falling 3% per decade"),
       ("F70", "Static F10.7 = 70"), ("F110", "Static F10.7 = 110"), ("F123", "Static F10.7 = 123 (cycle mean)"), ("F150", "Static F10.7 = 150"), ("F200", "Static F10.7 = 200"),
       ("pess", "Pessimistic operations (η 90%, disposal 85%, 2%/yr)"), ("excel", "Excellent operations (η 99.9%, disposal 99%, 0.2%/yr)")]
rows = [["Variation (one at a time, N = 100,000)", "R (95% CI)", "Ratio to baseline", "Runs stopped"], ["Baseline (8 seeds)", civ(base), "1", f"{S['scan550_N100000']['runaway']}/8"]]
for k, l in lab:
    d = S.get(f"ops_{k}")
    if not d:
        continue
    col = d["runaway"] > d["n"] // 2
    rows.append([l, "> 1 (runs explode)" if col else civ(d["R_eff"]), "–" if col else sig(d["R_eff"][0] / base[0]), f"{d['runaway']}/{d['n']}"])
    M[f"ops_{k}"] = "collapse" if col else sig(d["R_eff"][0] / base[0]); M[f"opsR_{k}"] = civ(d["R_eff"]); M[f"opsrun_{k}"] = f"{d['runaway']} of {d['n']}"
T["t5"] = dict(widths=[4300, 2300, 1500, 1260], rows=rows)

# ---------------- numerics
lab = [("dt5", "Time step 5 d"), ("dt2", "Time step 2.5 d"), ("bin1", "Altitude bin 1.25 km"), ("bin2", "Altitude bin 2.5 km"), ("bin10", "Altitude bin 10 km"),
       ("sp100", "100 super-particles per breakup"), ("sp800", "800 super-particles per breakup"), ("ej1", "Ejecta released every step"), ("ej6", "Ejecta released every 6 steps"),
       ("thick10", "Shell 10 km thick (550–560 km)"), ("thick20", "Shell 20 km thick (550–570 km)")]
rows = [["Numerical setting (N = 100,000)", "R (95% CI)", "Ratio to baseline"], ["Baseline: 10 d step, 5 km bins, shell 550–555 km, 200 super-particles, ejecta every 3 steps", civ(base), "1"]]
for k, l in lab:
    d = S.get(f"num_{k}")
    if d:
        rows.append([l, civ(d["R_eff"]), sig(d["R_eff"][0] / base[0])]); M[f"num_{k}"] = f"{100*(d['R_eff'][0]/base[0]-1):+.0f}%".replace("-", "−")
T["t6"] = dict(widths=[5000, 2600, 1760], rows=rows)

# ---------------- altitude
alt = {}
for k, d in S.items():
    if k.startswith("alt_h"):
        h = int(k.split("_")[1][1:]); n = int(k.split("N")[1]); alt.setdefault(h, {})[n] = d
alt[550] = {n: S[f"scan550_N{n}"] for n in (30000, 100000) if f"scan550_N{n}" in S}
rows = [["Shell altitude (km)", "R at N = 30,000", "R at N = 100,000", "R at N = 300,000", "Other points", "Derelict lifetime at F10.7 = 110 (yr)", "N at which R = 1"]]
for h in sorted(alt):
    cells = []; pts = []
    for n in sorted(alt[h]):
        d = alt[h][n]; col = d["runaway"] > d["n"] // 2
        pts.append((n, d["R_eff"][0], col))
    def c_(n):
        d = alt[h].get(n)
        if d is None: return "–"
        return "explodes" if d["runaway"] > d["n"] // 2 else civ(d["R_eff"])
    other = "; ".join(f"{c_(n)} at {n//1000}k" for n in sorted(alt[h]) if n not in (30000, 100000, 300000))
    nc = "–"
    good = [(n, r) for n, r, c in pts if not c and r > 0]
    for (n0, r0), (n1_, r1) in zip(good[:-1], good[1:]):
        if r0 < 1 <= r1: nc = "≈ " + rnd(cross(n0, r0, n1_, r1), 5000)
    if nc == "–":
        # threshold bracketed by the last stable point and the first exploding one
        st = [n for n, r, c in pts if not c]; ex = [n for n, r, c in pts if c]
        if st and ex and min(ex) > max(st):
            n0, r0 = max(st), [r for n, r, c in pts if n == max(st)][0]; n1_ = min(ex)
            nc = f"{n0:,}–{n1_:,}"
        elif st and not ex:
            nc = f"> {max(st):,}"
    if h == 550: nc = "≈ " + M["ncrit"]
    rows.append([str(h), c_(30000), c_(100000), c_(300000), other or "–", f"{V['derelict_alt_F110'][str(h)]:.1f}", nc]); M[f"altnc_{h}"] = nc
T["t7"] = dict(widths=[1000, 1450, 1450, 1450, 1700, 1100, 1210], rows=rows)
M.update(tau_alt_450=f"{V['derelict_alt_F110']['450']:.1f}", tau_alt_700=f"{V['derelict_alt_F110']['700']:.0f}")

# ---------------- target size, ejecta, V2 Mini
M["rb1_R300"] = sig(Rm("rb1_N300000")); M["rb1_R500"] = sig(Rm("rb1_N500000")); M["rb1_run500"] = f"{stopped('rb1_N500000')[0]} of 5"; M["rb1_run600"] = f"{stopped('rb1_N600000')[0]} of 5"
M["rb1_short"] = "about 550,000"
M["noej_R150"] = sig(Rm("noej_N150000")); M["noej_run200"] = f"{stopped('noej_N200000')[0]} of 6"; M["noej_short"] = "about 175,000"
v2 = {}
for k, d in S.items():
    if k.startswith("v2r"):
        r = int(k[3:5]) / 10; n = int(k.split("N")[1]); v2.setdefault(r, {})[n] = d
rows = [["Satellite class and lethal radius", "Points simulated: R (runs exploding)", "Threshold population"]]
thr = {}
for r in sorted(v2):
    pts = sorted(v2[r]); txt = "; ".join(f"{n//1000}k: " + ("explodes " if v2[r][n]["runaway"] > v2[r][n]["n"] // 2 else "") + f"{sig(v2[r][n]['R_eff'][0])} ({v2[r][n]['runaway']}/{v2[r][n]['n']})" for n in pts)
    st = [n for n in pts if v2[r][n]["runaway"] <= v2[r][n]["n"] // 2 and v2[r][n]["R_eff"][0] < 1]; ex = [n for n in pts if n not in st]
    n0 = max(st); n1_ = min(n for n in ex if n > n0)
    d0, d1 = v2[r][n0], v2[r][n1_]
    est = cross(n0, d0["R_eff"][0], n1_, d1["R_eff"][0]) if d1["runaway"] <= d1["n"] // 2 and d1["R_eff"][0] > 1 else 0.5 * (n0 + n1_)
    thr[r] = est; rows.append([f"V2 Mini class, {r:.1f} m", txt, f"about {rnd(est, 5000)} ({n0//1000}k–{n1_//1000}k)"])
    M[f"v2thr_{int(r*10):02d}"] = f"about {rnd(est, 5000)}"
rows += [["Reference class, 2 m", f"see Table 4", f"{M['ncrit']} ({M['ncrit_lo']}–{M['ncrit_hi']})"],
         ["Reference class, 1 m", f"300k: {M['rb1_R300']} (0/5); 500k: {M['rb1_R500']} ({M['rb1_run500']}); 600k: explodes (5/5)", "about 550,000 (500k–600k)"],
         ["Reference class, 2 m, no ejecta", f"150k: {M['noej_R150']} (0/6); 200k: explodes ({M['noej_run200']})", "about 175,000 (150k–200k)"]]
T["tV"] = dict(widths=[2600, 4600, 2160], rows=rows)

# ---------------- benchmarks
r3 = lambda x: f"{round(x, -3):,.0f}"
M.update(kam_sim=r3(B["kam_sim_threshold"]), kam_lo=r3(B["kam_sim_threshold_ci"][0]), kam_hi=r3(B["kam_sim_threshold_ci"][1]), kam_static=r3(B["kam_static130_threshold"]),
         kam_formula=r3(B["kam_analytic"]["F130"]["sim_params"]), kam_lewis=r3(B["kam_analytic"]["F130"]["lewis_params"]), kam_frac=f"{100*B['frac_perigee_in_shell']:.0f}",
         kam_cyc=f"{100*(1-B['kam_sim_threshold']/B['kam_static130_threshold']):.0f}", kam_ratio=f"{B['kam_static130_threshold']/B['kam_analytic']['F130']['sim_params']:.1f}",
         kam_N0=f"{B['sim_frag']['N0']:.0f}", kam_mA=f"{B['sim_frag']['mA']:.0f}", kam_sig=f"{B['sim_frag']['sigma_f']:.1f}",
         crash_thiele=f"{B['crash']['thiele_per_yr']:.0f}", crash_ours=f"{B['crash']['ours_per_yr']:.0f}", crash_ratio=f"{B['crash']['ratio']:.1f}")
Lg = load("legend"); e = [sum(v for k, v in r_["chan_exp"].items() if k in ("D-D", "D-Fc")) / 100 for r_ in Lg]
M.update(legend_rate=sig(np.mean(e)), legend_lo=sig(np.min(e)), legend_hi=sig(np.max(e)), legend_n=str(len(Lg)),
         legend_f_lo=f"{0.11/np.mean(e):.0f}", legend_f_hi=f"{0.20/np.mean(e):.0f}")
T["t3"] = dict(widths=[3000, 2200, 2400, 1760], rows=[
    ["Check", "This work", "Reference", "Source"],
    ["Kernel K̂(53°, 53°)", M["k5353"], "0.814 (brute force)", "kernel.py"],
    ["Kernel K̂(30°, 97.7°)", M["k3097"], "1.013 (brute force)", "kernel.py"],
    ["Kernel K̂(97.7°, 97.7°)", M["k9797"], "1.387 (brute force)", "kernel.py"],
    ["Trackable fragments, 10 kg on 260 kg (breakup model / after mass conservation)", f"{M['n_tr_sbm']} / {M['n_tr_kept']}", "342", "SBM [3]"],
    ["Fragment lifetime, e = 0.03, vs perigee-density shortcut", f"{M['kh_003']}× longer", "orbit-averaged theory", "King-Hele [42]"],
    ["Legacy population, catastrophic collisions / yr", f"{M['legend_rate']} expected ({M['legend_n']} seeds)", "0.11–0.20", "LEGEND [8]"],
    ["Runaway number, no avoidance, 550 km, F10.7 = 130", M["kam_static"] + " satellites", M["kam_formula"] + " (formula, our fragments); " + M["kam_lewis"] + " (fragments of [48])", "Kessler and Anz-Meador [47]"],
    ["Uncontrolled 30 km shell, 3,620 satellites, 300 m²: collisions / yr", M["crash_ours"], M["crash_thiele"], "Thiele et al. [38]"]])

# ---------------- Starmind
def smcase(nm):
    R_ = load(nm); col = [r for r in R_ if r["runaway"] is not None]
    if not R_:
        return None
    yrs = [cal(r["runaway"]) for r in col]; fleet = [max(r["Y"]["NA_main"]) if "NA_main" in r["Y"] else max(r["Y"]["NA"]) for r in col]
    lo_share = [np.sum(r["Y"]["cat_lo"]) / max(np.sum(r["Y"]["cat"]), 1) for r in R_ if "cat_lo" in r["Y"]]
    # doubling time of the catastrophic rate in the five years before the stop
    dbl = []
    for r in col:
        y = np.array(r["Y"]["cat"]); end = int(r["runaway"]); seg = y[max(0, end - 6):end]
        if len(seg) >= 4 and (seg > 0).sum() >= 3:
            sl = np.polyfit(np.arange(len(seg))[seg > 0], np.log(seg[seg > 0]), 1)[0]
            if sl > 0: dbl.append(np.log(2) / sl)
    return dict(n=len(R_), ncol=len(col), yr=(f"{min(yrs)}" if min(yrs) == max(yrs) else f"{min(yrs)}–{max(yrs)}") if yrs else "–",
                fleet=(rnd(np.mean(fleet)) if fleet else "–"), lo=float(np.mean(lo_share)) if lo_share else np.nan, dbl=float(np.median(dbl)) if dbl else np.nan,
                yrs=yrs, fleets=fleet)
rows = [["Scenario", "Operations", "Satellite contact", "Ejecta", "Existing Starlink fleet", "Outcome (runs)", "Year stopped", "Fleet when stopped"]]
allp1, allfu = [], []
for pre, ej, bg in (("sm", "on", "yes"), ("smne", "off", "yes"), ("smnb", "on", "no")):
    for sc, scl in (("phase1", "Cleared groups (< 600 km), 199,880"), ("full", "All six groups, 10⁶")):
        for ops, ol in (("fccmin", "baseline"), ("hirel", "high reliability")):
            for xs_, xl in (("env", "bus–array counted"), ("bus", "bus–bus only")):
                nm = f"{pre}_{sc}_{ops}_{xs_}"; c = smcase(nm)
                if not c:
                    continue
                out = f"explodes {c['ncol']}/{c['n']}" if c["ncol"] else f"stable {c['n']}/{c['n']}"
                rows.append([scl, ol, xl, ej, bg, out, c["yr"], c["fleet"]]); M[nm + "_yr"] = c["yr"]; M[nm + "_fleet"] = c["fleet"]
                (allp1 if sc == "phase1" else allfu).append(c)
T["t8"] = dict(widths=[1900, 1250, 1300, 700, 1000, 1150, 1000, 1060], rows=rows)
p1y = [y for c in allp1 for y in c["yrs"]]; fuy = [y for c in allfu for y in c["yrs"]]
M.update(sm_p1_lo=str(min(p1y)), sm_p1_hi=str(max(p1y)), sm_fu_lo=str(min(fuy)), sm_fu_hi=str(max(fuy)),
         sm_p1_fleet=f"{rnd(min(f for c in allp1 for f in c['fleets']))} to {rnd(max(f for c in allp1 for f in c['fleets']))}",
         sm_fu_fleet=f"{rnd(min(f for c in allfu for f in c['fleets']))} to {rnd(max(f for c in allfu for f in c['fleets']))}")
fl = [smcase(f"sm_full_{o}_{x}") for o in ("fccmin", "hirel") for x in ("env", "bus")]
M["sm_full_lo_share"] = f"{100*np.nanmean([c['lo'] for c in fl]):.0f}"
dbl = [c["dbl"] for c in allp1 + allfu if np.isfinite(c["dbl"])]; M["sm_dbl"] = f"{min(dbl):.1f}–{max(dbl):.1f}" if dbl else "n/a"
rows = [["Cleared groups, variant", "Fleet target", "Outcome (runs)", "Year stopped"]]
for nm, l, tgt in (("smpk_phase1_hirel_bus", "High reliability, bus–bus, 10% of small hits disable", "199,880"),
                   ("smpk_phase1_fccmin_env", "Baseline, bus–array, 10% of small hits disable", "199,880"),
                   ("smpk_full_hirel_bus", "All six groups: high reliability, bus–bus, 10% disable", "1,000,000")):
    c = smcase(nm); rows.append([l, tgt, (f"explodes {c['ncol']}/{c['n']}" if c["ncol"] else f"stable {c['n']}/{c['n']}"), c["yr"]]); M[nm + "_yr"] = c["yr"]
T["t9"] = dict(widths=[4600, 1300, 1900, 1560], rows=rows)
env = [["Satellites in the two groups below 600 km", "Baseline reliability, array contact counted", "Baseline, bus contact only", "High reliability, array contact counted", "High reliability, bus contact only"]]
def ecell(nm):
    d = S.get(nm)
    if not d: return "–"
    if d["runaway"] > d["n"] // 2: return f"explodes ({d['runaway']}/{d['n']})"
    st = "" if d["runaway"] == 0 else f"; {d['runaway']}/{d['n']} explode"
    return f"R = {sig(d['R_eff'][0])}; {sig(d['cat_yr'][0])} cat./yr{st}"
for tot in (5000, 10000, 20000, 30000, 40000, 50000, 70000, 100000):
    env.append([f"{tot:,}"] + [ecell(f"smcap_{tot}_{v}") for v in ("fccmin_env", "fccmin_bus", "hirel_env", "hirel_bus")])
T["t10"] = dict(widths=[1600, 1950, 1950, 1950, 1910], rows=env)
for tot in (20000, 30000, 50000):
    for v in ("fccmin_env", "fccmin_bus", "hirel_env", "hirel_bus"):
        d = S.get(f"smcap_{tot}_{v}")
        if d: M[f"env_{tot//1000}k_{v}"] = sig(d["R_eff"][0])
# per-manoeuvre collision requirement in a data-centre shell (20,000, baseline, bus-only and array contact)
for v in ("fccmin_bus", "fccmin_env"):
    R_ = load(f"smcap_20000_{v}"); man = np.mean([np.mean([m for m in r["Y"]["man"][15:] if m > 0]) for r in R_]); catr = S[f"smcap_20000_{v}"]["cat_yr"][0]
    M[f"dc_man_{v}"] = f"{man:.0f}"; M[f"dc_pman_{v}"] = sig(catr / (man * 20000), 1)

# ---------------- discussion
d = S["scan550_N100000"]; man = d["man"][0]; M["man_100k"] = f"{man:.0f}"; M["man_fleet"] = sig(man * 1e5 / 1e6, 2) + " million"; M["p_man"] = sig(d["cat_yr"][0] / (man * 1e5), 1)
vK = 7.58e3 * 1.2
for h, nm in ((557.5e3, "lo"), (972.5e3, "hi")):
    _, n1h = ks.bg_profile(np.array([h]), ks.Cfg()); M[f"perf_{nm}"] = sig(float(n1h[0]) * vK * ks.YR * 500.0, 2)
M["perf_5yr"] = f"{100*(1-np.exp(-float(M['perf_hi'])*5)):.0f}"
M["red_rms"] = f"{100*(np.exp(RJ['rms'])-1):.0f}"; M["red_in"] = f"{RJ['inside']} of {RJ['ntest']}"

json.dump(M, open("paper/p1nums.json", "w"), indent=1, ensure_ascii=False)
json.dump(T, open("paper/tables_auto.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(M, indent=0, ensure_ascii=False))
for k in ("tL", "tV", "t8", "t10"):
    print(k); [print("  " + " | ".join(r)) for r in T[k]["rows"]]
