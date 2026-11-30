"""Compute every number quoted in the manuscript (results/nums.json) and its tables (paper/tables.json)."""
import json, os, numpy as np, kessler_sim2 as ks
from analyze import load, ci, summ
S = json.load(open("results/summary.json")); V = json.load(open("results/validate.json")); F = json.load(open("results/fit.json"))
N = {}
def sig(x, n=2):
    if x is None or not np.isfinite(x): return "n/a"
    if x == 0: return "0"
    e = int(np.floor(np.log10(abs(x)))); 
    if -3 <= e < 5:
        d = max(n - 1 - e, 0); return f"{x:,.{d}f}"
    m = x / 10 ** e; return f"{m:.{n-1}f}×10" + "^{" + str(e).replace("-", "−") + "}"
def rnd(x, to): return f"{int(round(x / to) * to):,}"
def civ(t, n=2): return f"{sig(t[0], n)} ({sig(t[1], n)}–{sig(t[2], n)})"
# --- model/validation numbers
N.update(f107_mean=f"{V['f107_mean']:.0f}", f107_lo=f"{V['f107_p5_p95'][0]:.0f}", f107_hi=f"{V['f107_p5_p95'][1]:.0f}",
         tau70=f"{V['derelict_550']['70']:.1f}", tau110=f"{V['derelict_550']['110']:.1f}", tau200=f"{V['derelict_550']['200']:.1f}", tau150=f"{V['derelict_550']['150']:.1f}",
         kh_001=f"{V['frag_e']['0.01'][0]/V['frag_e']['0.01'][1]:.1f}", kh_003=f"{V['frag_e']['0.03'][0]/V['frag_e']['0.03'][1]:.0f}",
         k5353=f"{V['khat']['53-53']:.2f}", k2929=f"{V['khat']['29-29']:.2f}", k9797=f"{V['khat']['97-97']:.2f}", k2997=f"{V['khat']['29-97']:.2f}",
         dv70=f"{V['dv_550']['70']:.1f}", dv110=f"{V['dv_550']['110']:.1f}", dv200=f"{V['dv_550']['200']:.0f}")
hc = np.array([552.5e3, 802.5e3]); n10, n1 = ks.bg_profile(hc, ks.Cfg())
N.update(bg10_550=sig(n10[0] * 1e9), bg1_550=sig(n1[0] * 1e9), bg1_800=sig(n1[1] * 1e9))
# --- scan
N.update(ncrit=rnd(F["Ncrit"], 1000), ncrit_lo=rnd(F["Ncrit_lo"], 1000), ncrit_hi=rnd(F["Ncrit_hi"], 1000), alpha=sig(F["alpha"], 3), beta=sig(F["beta"], 3),
         ncrit_closed=rnd(F["Ncrit_closed"], 1000))
Ns = sorted(int(k.split("N")[1]) for k in S if k.startswith("scan550_N"))
ec = {n: S[f"scan550_N{n}"]["ecat_yr"][0] for n in Ns if S[f"scan550_N{n}"]["runaway"] == 0}
xs = np.array(sorted(ec)); ys = np.array([ec[n] for n in xs]); n1c = float(np.exp(np.interp(0.0, np.log(ys), np.log(xs))))
N["n_onecat"] = rnd(n1c, 1000)
rows = [["N (one shell)", "R (95% CI)", "r_{BB}", "r_{BD}", "r_{DB}", "Catastrophic collisions / yr", "Disabled by debris, % of fleet / yr", "Runs collapsed"]]
for n in Ns:
    d = S[f"scan550_N{n}"]; ok = d["runaway"] < d["n"]
    rows.append([f"{n:,}", civ(d["R_eff"]) if d["runaway"] <= d["n"] // 2 else ("> 1" if not ok else civ(d["R_eff"]) + " †"),
                 sig(d["r_BB"][0]) if ok else "–", sig(d["r_BD"][0]) if ok else "–", sig(d["r_DB"][0]) if ok else "–",
                 sig(d["cat_yr"][0]) if d["runaway"] == 0 else "–", sig(100 * d["kill_yr"][0] / n) if d["runaway"] == 0 else "–", f"{d['runaway']}/{d['n']}"])
T = {"t4": dict(widths=[1050, 1750, 850, 850, 950, 1250, 1400, 1260], rows=rows)}
for n in (10000, 50000, 80000):
    d = S[f"scan550_N{n}"]; N[f"R_{n}"] = civ(d["R_eff"]); N[f"cat_{n}"] = sig(d["cat_yr"][0]); N[f"rbd_{n}"] = sig(d["r_BD"][0]); N[f"rbb_{n}"] = sig(d["r_BB"][0]); N[f"rdb_{n}"] = sig(d["r_DB"][0])
    N[f"kill_{n}"] = sig(100 * d["kill_yr"][0] / n); N[f"ND_{n}"] = rnd(d["ND"][0], 10); N[f"ind_{n}"] = f"{100*d['r_BD'][0]*d['r_DB'][0]/d['R_eff'][0]:.0f}"
N["pred_50000"] = sig(F["pred"]["50000"]); N["pred_80000"] = sig(F["pred"]["80000"]); N["mean_80000"] = sig(F["mean"]["80000"])
tr = [r["runaway"] for n in Ns for r in load(f"scan550_N{n}") if n >= 150000 and r["runaway"] is not None]
N["t_collapse_150"] = f"{np.min([r['runaway'] for r in load('scan550_N150000')]):.0f} and {np.max([r['runaway'] for r in load('scan550_N150000')]):.0f}"
if "scan550_N1000000" in S: N["t_collapse_1m"] = f"{np.mean([r['runaway'] for r in load('scan550_N1000000')]):.1f}"
# --- progeny check
for n in (50000,):
    a = {r["seed"]: r for r in load(f"scan550_N{n}")}; b = {r["seed"]: r for r in load(f"nostrike_N{n}")}
    diff = [a[s]["E_cat_tot"] - b[s]["E_cat_tot"] for s in a if s in b]; R = S[f"scan550_N{n}"]["R_eff"][0]
    N["prog_meas"] = civ(ci(diff)); N["prog_pred"] = sig(R / (1 - R)); N["prog_n"] = str(len(diff))
# --- solar
def R(nm): return S[nm]["R_eff"] if nm in S and S[nm] else (np.nan,) * 3
if "ops_F70" in S:
    N.update(R_F70=civ(R("ops_F70")), R_F110=civ(R("ops_F110")), R_F150=civ(R("ops_F150")), R_F200=civ(R("ops_F200")), solar_ratio=f"{R('ops_F70')[0]/R('ops_F200')[0]:.0f}",
             jensen=f"{S['scan550_N50000']['R_eff'][0]/np.interp(float(N['f107_mean']), [70,110,150,200], [R('ops_F70')[0],R('ops_F110')[0],R('ops_F150')[0],R('ops_F200')[0]]):.1f}")
    runs = [r for n in (20000, 30000, 50000, 60000, 70000) for r in load(f"scan550_N{n}")]
    x = np.array([np.mean(r["Y"]["f107"][20:24]) for r in runs]); y = np.array([np.log(r["R_eff"] / S[f"scan550_N{int(n)}"]["R_eff"][0]) for r, n in zip(runs, np.repeat((20000, 30000, 50000, 60000, 70000), 8))])
    N["phase_corr"] = f"{np.corrcoef(x, y)[0,1]:.2f}"
    # --- ops table
    base = S["scan550_N50000"]["R_eff"][0]
    lab = [("eta0", "Avoidance disabled (η = 0)"), ("eta90", "η = 90%"), ("eta999", "η = 99.9%"), ("pmd85", "Disposal success 85%"), ("pmd99", "Disposal success 99%"),
           ("fail2", "Failure rate 2%/yr"), ("fail02", "Failure rate 0.2%/yr"), ("tcat0", "Fragments tracked at once (τ_{cat} = 0)"), ("tcat7", "τ_{cat} = 7 d"), ("tcat90", "τ_{cat} = 90 d"),
           ("darea25", "Derelict drag area 25 m²"), ("darea6", "Derelict drag area 6.25 m²"), ("rbus1", "Hard-body radius 1 m"), ("bg0", "No background flux"), ("bg3", "Background ×3"),
           ("noej", "No cratering ejecta"), ("pk03", "30% of small bus hits disable"), ("pk01", "10% of small bus hits disable"), ("sbm2", "Breakup fragment count ×2"), ("notransit", "No transit traffic"), ("F70", "Static F10.7 = 70"), ("F110", "Static F10.7 = 110"),
           ("F150", "Static F10.7 = 150"), ("F200", "Static F10.7 = 200"), ("pess", "Pessimistic operations (η 90%, disposal 85%, 2%/yr)"), ("excel", "Excellent operations (η 99.9%, disposal 99%, 0.2%/yr)")]
    rows = [["Variation (one at a time, N = 50,000)", "R (95% CI)", "Ratio to baseline", "Collapsed"], ["Baseline (8 seeds)", civ(S["scan550_N50000"]["R_eff"]), "1", "0/8"]]
    for k, l in lab:
        d = S.get(f"ops_{k}")
        if not d: continue
        col = d["runaway"] > d["n"] // 2
        rows.append([l, "> 1 (collapse)" if col else civ(d["R_eff"]), "–" if col else sig(d["R_eff"][0] / base), f"{d['runaway']}/{d['n']}"])
        N[f"ops_{k}"] = "collapse" if col else sig(d["R_eff"][0] / base); N[f"opsR_{k}"] = civ(d["R_eff"])
    T["t5"] = dict(widths=[4300, 2300, 1500, 1260], rows=rows)
if "num_dt5" in S:
    lab = [("dt5", "Time step 5 d"), ("dt2", "Time step 2.5 d"), ("bin2", "Altitude bin 2.5 km"), ("bin10", "Altitude bin 10 km"), ("sp100", "100 super-particles per breakup"),
           ("sp800", "800 super-particles per breakup"), ("ej1", "Ejecta released every step"), ("ej6", "Ejecta released every 6 steps"), ("thick20", "Shell spread over 20 km")]
    rows = [["Numerical setting (N = 50,000)", "R (95% CI)", "Ratio to baseline"], ["Baseline: 10 d step, 5 km bins, 200 super-particles, ejecta every 3 steps", civ(S["scan550_N50000"]["R_eff"]), "1"]]
    for k, l in lab:
        d = S.get(f"num_{k}")
        if d: rows.append([l, civ(d["R_eff"]), sig(d["R_eff"][0] / S["scan550_N50000"]["R_eff"][0])]); N[f"num_{k}"] = sig(d["R_eff"][0] / S["scan550_N50000"]["R_eff"][0])
    T["t6"] = dict(widths=[5000, 2600, 1760], rows=rows)
# --- altitude
alt = {}
for k, d in S.items():
    if k.startswith("alt_h"):
        h = int(k.split("_")[1][1:]); n = int(k.split("N")[1]); alt.setdefault(h, {})[n] = d
if alt:
    alt[550] = {n: S[f"scan550_N{n}"] for n in (10000, 30000, 100000)}
    rows = [["Shell altitude (km)", "R at N = 10,000", "R at N = 30,000", "R at N = 100,000", "Derelict lifetime at F10.7 = 110 (yr)", "N at which R = 1 (interpolated)"]]
    for h in sorted(alt):
        cells = []; pts = []
        for n in (10000, 30000, 100000):
            d = alt[h].get(n)
            if d is None: cells.append("–"); continue
            col = d["runaway"] > d["n"] // 2
            cells.append("> 1 (collapse)" if col else civ(d["R_eff"])); pts.append((n, 30.0 if col else d["R_eff"][0], col))
        nc = "–"
        for (n0, r0, c0), (n1_, r1, c1) in zip(pts[:-1], pts[1:]):
            if r0 < 1 <= r1:
                nc = ("≈ " + rnd(np.exp(np.log(n0) + (0 - np.log(r0)) * np.log(n1_ / n0) / np.log(r1 / r0)), 1000)) if not c1 else f"{n0:,}–{n1_:,}"
        if pts and pts[0][1] >= 1: nc = "< 10,000"
        if pts and pts[-1][1] < 1: nc = "> 100,000"
        if h == 550: nc = "≈ " + N["ncrit"]
        rows.append([str(h), *cells, f"{V['derelict_alt_F110'][str(h)]:.1f}", nc]); N[f"altnc_{h}"] = nc
    T["t7"] = dict(widths=[1200, 1750, 1750, 1750, 1500, 1410], rows=rows)
# --- starmind
smrows = [["Scenario", "Operations", "Sat-on-sat contact", "Ejecta", "Outcome (runs)", "Collapse year", "Fleet at collapse"]]
for pre, ej in (("sm", "SBM"), ("smne", "off")):
    for sc, scl in (("phase1", "Cleared shells (< 600 km), 199,880 sats"), ("full", "All six groups, 10⁶ sats")):
        for ops, ol in (("fccmin", "95% disposal, 0.5%/yr"), ("hirel", "99% disposal, 0.1%/yr")):
            for xs_, xl in (("env", "bus–array"), ("bus", "bus–bus only")):
                nm = f"{pre}_{sc}_{ops}_{xs_}"; R_ = load(nm)
                if not R_: continue
                col = [r for r in R_ if r["runaway"] is not None]
                yr = f"{2030 + np.mean([r['runaway'] for r in col]):.0f}" if col else "–"
                na = rnd(np.mean([max(r["Y"]["NA"]) for r in col]), 1000) if col else "–"
                if col: out = f"collapse {len(col)}/{len(R_)}"
                else: out = f"stable {len(R_)}/{len(R_)}; {sig(np.mean([np.mean(r['Y']['cat'][15:]) for r in R_]))} cat./yr, {sig(100*np.mean([np.mean(r['Y']['kill'][15:]) for r in R_])/max(np.mean([max(r['Y']['NA']) for r in R_]),1))}%/yr disabled"
                smrows.append([scl, ol, xl, ej, out, yr, na]); N[nm] = out; N[nm + "_yr"] = yr; N[nm + "_na"] = na
if len(smrows) > 1: T["t8"] = dict(widths=[2100, 1450, 1100, 850, 1600, 1050, 1210], rows=smrows)
if S.get("legend"):
    d = S["legend"]; N.update(legend_rate=sig(d["cat_yr"][0]), legend_lo=sig(d["cat_yr"][1]), legend_hi=sig(d["cat_yr"][2]))
# --- discussion numbers
d = S["scan550_N10000"]; N["man_10000"] = sig(d["man"][0]); N["man_80000"] = sig(S["scan550_N80000"]["man"][0])
vK = 7.58e3 * 1.2
for h, nm in ((557.5e3, "lo"), (972.5e3, "hi")):
    _, n1h = ks.bg_profile(np.array([h]), ks.Cfg()); N[f"perf_{nm}"] = sig(float(n1h[0]) * vK * ks.YR * 500.0, 2)     # hits/yr on 500 m^2 mean projected array
json.dump(N, open("results/nums.json", "w"), indent=1, ensure_ascii=False)
os.makedirs("paper", exist_ok=True)
json.dump(T, open("paper/tables_auto.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(N, indent=0, ensure_ascii=False))
