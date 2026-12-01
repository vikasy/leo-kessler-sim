import json, numpy as np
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


D = json.load(open("results/design.json")); RJ = json.load(open("results/reduced.json")); P = RJ["P"]; P1 = json.load(open("paper/p1nums.json"))
E = D["elast"]; caps = D["caps"]; T = {}
T["t1"] = dict(widths=[1500, 4400, 1900, 1560], rows=[["Symbol", "Meaning", "Value", "How obtained"],
 ["b", "direct breakups per satellite present, from fragments that are never tracked in time", sig(P["b"], 3), "fitted"],
 ["b₁", "the same, per unit of (1 − η): tracked fragments that are not avoided", sig(P["b1"], 3), "fitted"],
 ["b₂", "the same, per derelict present (per unit φτ)", sig(P["b2"], 3), "fitted"],
 ["d", "satellites disabled per breakup, per satellite present", sig(P["d"], 3), "fitted"],
 ["c₀", "breakups per derelict caused by the background", sig(P["c0"], 3), "fitted"],
 ["g", "breakups per derelict-year per working satellite, if not avoided", sig(P["g"], 3), "fitted"],
 ["h", "breakups per derelict-year per other derelict", sig(P["h"], 3), "fitted"],
 ["τ", "mean time a derelict stays in orbit at 550 km", "2.3 yr", "from Part I runs"],
 ["L", "service life", "7 yr", "assumed"]])
names = {"ops_eta999": "Avoidance 99.9%", "ops_pmd85": "Disposal 85%", "ops_pmd99": "Disposal 99%", "ops_fail02": "Failures 0.2%/yr", "ops_pess": "Pessimistic operations", "ops_excel": "Excellent operations",
         "ops_rbus1": "Lethal radius 1 m", "ops_pk03": "30% of small hits disable", "ops_pk01": "10% of small hits disable", "ops_darea25": "Derelict drag area 25 m²", "ops_darea6": "Derelict drag area 6.25 m²",
         "scan550_N100000": "100,000 satellites (baseline)", "scan550_N120000": "120,000 satellites", "scan550_N130000": "130,000 satellites"}
rows = [["Held-out case (100,000 satellites unless stated)", "Simulated R (95% interval)", "Reduced model", "Model / simulation"]]
for r in RJ["rows"]:
    if r["grp"] == "test": rows.append([names[r["nm"]], f"{sig(r['sim'])} ({sig(r['lo'])}–{sig(r['hi'])})", sig(r["mod"]), f"{r['ratio']:.2f}"])
T["t2"] = dict(widths=[3900, 2500, 1500, 1460], rows=rows)
CJ = json.load(open("results/consensus.json")); GS = json.load(open("results/govsum.json")); TD = json.load(open("results/tacdemo.json")); S1 = json.load(open("results/summary.json"))
T["t3"] = dict(widths=[1500, 1500, 1300, 1400, 1300, 1180, 1180], rows=[["Planes × satellites", "Satellites", "Diameter D", "Tolerance", "Exchanges to stop", "At 50 ms", "At 0.5 s"]] +
    [[f"{r['P']} × {r['S']}", f"{r['N']:,}", str(r["D"]), f"{100*r['rho']:.0f}%", f"{r['iters']:,}", f"{r['hours_50ms']*60:.1f} min", (f"{r['hours_500ms']*60:.0f} min" if r["hours_500ms"] < 1 else f"{r['hours_500ms']:.1f} h")] for r in CJ["stop"]])
dn = {"starlink_50k_strike": "Starlink type, 50,000; 10 kg strike on one satellite", "starlink_50k_satsat": "Starlink type, 50,000; two satellites collide", "starlink_100k_satsat": "Starlink type, 100,000; two satellites collide",
      "dc_20k_satsat": "Data-center type, 20,000; two satellites collide", "dc_200k_satsat": "Data-center type, 199,880; two satellites collide"}
T["t4"] = dict(widths=[3700, 1100, 1400, 1500, 1660], rows=[["Fleet and event", "Exposed area", "Background impacts / day", "Extra impacts / day", "Time to 5σ"]] +
    [[dn[k], f"{v['area']:.0f} m²", sig(v["base_per_day"]), sig(v["extra_per_day"]), (f"{v['days_5sigma']:.0f} days" if v["days_5sigma"] >= 1 else "under 3 hours")] for k, v in CJ["detect"].items()])
rows = [["Nominal shell", "Governor", "Runs collapsed", "Catastrophic collisions / yr", "Mean fleet", "Minimum fleet", "Time in protective attitude", "Time in launch hold"]]
gl = {"hold": "launch hold", "post": "protective attitude", "both": "both", "fleet": "both, on-board inputs (5% error)", "fleet20": "both, on-board inputs (20% error)", "const": "both, no solar input"}
for Nn in (100000, 150000, 160000, 200000, 250000, 300000):
    d = S1.get(f"scan550_N{Nn}")
    if d: rows.append([f"{Nn:,}", "none", f"{d['runaway']}/{d['n']}", sig(d["cat_yr"][0]) if d["runaway"] == 0 else "–", "–", "–", "–", "–"])
    for g in ("hold", "post", "both", "fleet", "fleet20", "const"):
        o = GS.get(f"{g}_{Nn}")
        if o: rows.append([f"{Nn:,}", gl[g], f"{o['collapse']}/{o['n']}", sig(o["cat"]), rnd(o["NA_mean"], 1000), rnd(o["NA_min"], 1000), f"{100*o['post']:.0f}%", f"{100*o['hold']:.0f}%"])
T["t5"] = dict(widths=[1150, 1500, 1050, 1300, 1050, 1100, 1150, 1060], rows=rows)
C2 = json.load(open("results/consensus2.json")); LT = json.load(open("results/lattice.json"))
T["tA"] = dict(widths=[1400, 2300, 1200, 1250, 1250, 1100, 860], rows=[["Planes × satellites", "Satellites removed", "Working", "Failed, true", "Failed, fleet estimate", "Exchanges", "At 50 ms"]] +
    [[f"{r['P']} × {r['S']}", r["case"], f"{r['working']:,}", f"{100*r['f_true']:.2f}%", f"{100*r['f_est']:.2f}%", f"{max(r['iters_census'], r['iters_dens']):,}", f"{r['min_50ms']:.1f} min"] for r in C2])
fm = lambda x: (f"{x:,.0f} m" if x >= 10 else f"{x:.1f} m") if x < 1e4 else f"{x/1e3:,.0f} km"
an = {"U": ("No control", "–", "–"), "C": ("Neighbour's planned thrust, no measurement", "links", "1, 1 (not moved)"), "O": ("Planned thrust and own link ranging (observer)", "links", ", ".join(f"{e:.2f}" for e in sorted(set(round(x, 2) for x in LT["meta"]["eig_observer"]), reverse=True))), "S": ("Neighbour's navigation state", "links and satellite navigation", "–")}
yr_ = 365.25 * 86400
T["tB"] = dict(widths=[2900, 1500, 1100, 1000, 1000, 1000, 860], rows=[["What crosses the link", "Needs", "Copy-model poles", "Error after 1 day", "After 10 days", "After 60 days", "Thrust, m/s per yr"]] +
    [[an[k][0], an[k][1], an[k][2], fm(LT[k]["rms_1d"]), fm(LT[k]["rms_10d"]), fm(LT[k]["rms_60d"]), "0" if k == "U" else f"{LT[k]['u_rms']*yr_:.0f}"] for k in ("U", "C", "O", "S")])
T["t6"] = dict(widths=[2100, 4400, 2860], rows=[["Where", "What", "How often"],
    ["Each satellite", "Count silent links and impacts; measure own drag; run averaging, maximum and minimum consensus with its link neighbours", "A measurement about hourly"],
    ["Each satellite", "Range to link neighbours; run the spacing observer; thrust on the estimated disagreement", "Every few minutes"],
    ["Each satellite", "Evaluate the seven-constant model on the agreed numbers; adopt or leave the protective attitude with the rest of the fleet, at the step the stopping rule fires", "After each measurement"],
    ["Laser links", "Three numbers per averaged quantity per exchange, a restart counter, and the neighbour's planned thrust", "Tens of milliseconds to a second per exchange"],
    ["Between shell governors", "Send state (fleet size, derelict count), not plans; or run an observer on the receiving side", "Monthly is ample"],
    ["Ground", "Hold or release replacement launches on the fleet's reported state; pin the shell's absolute position; supply tracking of derelicts as a cross-check; set thresholds", "Daily"]])
T["t7"] = dict(widths=[5200, 2200, 1960], rows=[["A 1% increase in…", "changes R by", "Who controls it"],
 ["lethal (bus) radius", f"+{E['rb']:.1f}%", "designer"], ["number of satellites in the shell", f"+{E['N']:.1f}%", "operator, regulator"], ["time a derelict stays in orbit", f"+{E['tau']:.2f}%", "altitude, design, the Sun"],
 ["chance that a small hit disables the satellite", f"+{E['pk']:.2f}%", "designer"], ["fraction of disposals that fail", f"+{E['one_minus_p']:.2f}%", "operator"], ["random failure rate", f"+{E['gf']:.2f}%", "operator, designer"],
 ["fraction of tracked objects not avoided", f"+{E['one_minus_eta']:.2f}%", "operator"]])
T["t8"] = dict(widths=[3900, 1400, 1400, 1300, 1360], rows=[["Operations", "2 m bus", "1 m bus", "2 m bus, 30% of small hits disable", "2 m bus, margin relaxed to R ≤ 0.5"]] + [[c[0].replace(" (no derelicts, full avoidance of tracked objects)", ": no derelicts, every tracked object avoided"), rnd(c[1], 1000), rnd(c[2], 1000), rnd(c[3], 1000), rnd(c[4], 1000)] for c in caps])
rq = D["req"]; fmt = lambda v: "not achievable" if v is None else (f"{100*(1-v):.1f}%" if v < 1 else "any")
T["t9"] = dict(widths=[3000, 3180, 3180], rows=[["Satellites in the shell", "Disposal reliability needed, failures 0.5%/yr", "Disposal reliability needed, failures 0.1%/yr"]] + [[f"{int(n):,}", fmt(rq[n]["0.005"]), fmt(rq[n]["0.001"])] for n in rq if int(n) >= 40000])
json.dump(T, open("paper2/tables.json", "w"), ensure_ascii=False)
CEN = [r for r in C2 if r["P"] * r["S"] == 50000 and r["case"] == "5% at random"][0]
N = dict(rms=f"{100*(np.exp(RJ['rms'])-1):.0f}", inside=str(RJ["inside"]), ntest=str(RJ["ntest"]), R0=sig(D["R0"]), bb0=sig(D["split"][0]), bd0=sig(D["split"][1]), db0=sig(D["split"][2]),
         e_rb=f"{E['rb']:.1f}", e_N=f"{E['N']:.1f}", e_eta=f"{E['one_minus_eta']:.2f}", e_p=f"{E['one_minus_p']:.2f}", e_g=f"{E['gf']:.2f}",
         cap_fcc=rnd(caps[0][1], 1000), cap_pess=rnd(caps[1][1], 1000), cap_exc=rnd(caps[2][1], 1000), ceil2=rnd(D["ceiling2"], 1000), ceil1=rnd(D["ceiling1"], 1000), cap_fcc1=rnd(caps[0][2], 1000),
         ncrit=P1["ncrit"], rb1=P1["rb1_short"], req60=fmt(rq["60000"]["0.005"]), req80=fmt(rq["80000"]["0.001"]),
         it_lo=f"{min(r['iters'] for r in CJ['stop']):,}", it_hi=f"{max(r['iters'] for r in CJ['stop']):,}", it_1584=f"{[r for r in CJ['stop'] if r['N']==1584 and r['rho']==0.01][0]['iters']:,}",
         it_100k=f"{[r for r in CJ['stop'] if r['N']==100000 and r['rho']==0.01][0]['iters']:,}", min_100k=f"{[r for r in CJ['stop'] if r['N']==100000 and r['rho']==0.01][0]['hours_50ms']*60:.0f}",
         hr_100k=f"{[r for r in CJ['stop'] if r['N']==100000 and r['rho']==0.01][0]['hours_500ms']:.1f}", persat_sl=f"{1/CJ['detect']['starlink_50k_satsat']['per_sat_per_year']:.0f}", persat_dc=f"{CJ['detect']['dc_20k_satsat']['per_sat_per_year']:.1f}",
         base_sl=sig(CJ["detect"]["starlink_50k_satsat"]["base_per_day"]), extra_sl=sig(CJ["detect"]["starlink_50k_satsat"]["extra_per_day"]), det_sl=f"{CJ['detect']['starlink_50k_satsat']['days_5sigma']:.0f}", det_sl100=f"{CJ['detect']['starlink_100k_satsat']['days_5sigma']:.0f}",
         u_cat_100=sig(S1["scan550_N100000"]["cat_yr"][0]), g_mean_150=rnd(GS["both_150000"]["NA_mean"], 1000), g_min_150=rnd(GS["both_150000"]["NA_min"], 1000), h_mean_150=rnd(GS["hold_150000"]["NA_mean"], 1000), h_min_150=rnd(GS["hold_150000"]["NA_min"], 1000),
         p_cat_150=sig(GS["post_150000"]["cat"]), g_cat_150=sig(GS["both_150000"]["cat"]), g_cat_300=sig(GS["both_300000"]["cat"]), h_cat_150=sig(GS["hold_150000"]["cat"]), b_mean_100=rnd(GS["both_100000"]["NA_mean"], 1000),
         cap70=f"{round(json.load(open('results/bench.json'))['solar_swing']['70']['cap'], -3):,.0f}", cap200=f"{round(json.load(open('results/bench.json'))['solar_swing']['200']['cap'], -3):,.0f}", cen_est=f"{100*CEN['f_est']:.2f}", cen_true=f"{100*CEN['f_true']:.2f}", cen_it=f"{max(CEN['iters_census'], CEN['iters_dens']):,}", cen_min=f"{CEN['min_50ms']:.0f}",
         lat_free1=f"{LT['U']['days_to_1km']:.0f}", lat_free10=f"{LT['U']['days_to_10km']:.1f}", lat_c1=f"{LT['C']['days_to_1km']:.0f}", lat_o=f"{LT['O']['rms_60d']:.1f}", lat_s=f"{LT['S']['rms_60d']:.1f}", lat_dv=f"{LT['O']['u_rms']*yr_:.0f}",
         lat_eig=" and ".join(f"{e:.2f}" for e in sorted(set(round(x, 2) for x in LT["meta"]["eig_observer"]), reverse=True)), lat_t=f"{LT['torus']['gap_rms_end']:.1f}", lat_tdv=f"{LT['torus']['u_rms']*yr_:.0f}", lat_spread=f"{round(LT['torus']['spread'], -1):.0f}", lat_drift=f"{LT['torus']['common_drift']/1e3:.0f}",
         f_mean_150=rnd(GS["fleet_150000"]["NA_mean"], 1000), f_cat_150=sig(GS["fleet_150000"]["cat"]), g_cat_200=sig(GS["both_200000"]["cat"]), f20_cat_200=sig(GS["fleet20_200000"]["cat"]), c_mean_200=rnd(GS["const_200000"]["NA_mean"], 1000), c_cat_200=sig(GS["const_200000"]["cat"]), g_mean_200=rnd(GS["both_200000"]["NA_mean"], 1000), g_mean_300=rnd(GS["both_300000"]["NA_mean"], 1000), g_min_300=rnd(GS["both_300000"]["NA_min"], 1000), u_cat_70=sig(S1["scan550_N70000"]["cat_yr"][0]), u_run_160=f"{S1['scan550_N160000']['runaway']}/{S1['scan550_N160000']['n']}", u_run_200=f"{S1['scan550_N200000']['runaway']}/{S1['scan550_N200000']['n']}", n_gov=str(sum(v["n"] for v in GS.values())), n_onecat=P1["n_onecat"], cat50=P1["cat_50k"], r130m=sig([r for r in RJ["rows"] if r["nm"]=="scan550_N130000"][0]["mod"]), r130s=sig([r for r in RJ["rows"] if r["nm"]=="scan550_N130000"][0]["sim"]), ntrain=str(sum(1 for r in RJ["rows"] if r["grp"]=="train")), tau550=f"{S1['scan550_N100000']['tau'][0]:.1f}",
         g_cat_100=sig(GS["both_100000"]["cat"]), sig_n=f"{TD['params']['sig_n']:.0f}", rho_state=f"{TD['state']['rho']:.2f}", rho_obs=f"{TD['observer']['rho']:.2f}")
txt = open("paper2/p2.txt").read()
import re
for k, v in N.items(): txt = txt.replace("{{" + k + "}}", v)
miss = set(re.findall(r"\{\{(\w+)\}\}", txt)); print("missing", miss)
open("paper2/paper.txt", "w").write(txt); print(json.dumps(N))

# ---- renumber references by first appearance (text and tables)
import re as _re
_txt = open("paper2/paper.txt").read(); _body, _refs = _txt.split("# References\n"); _tj = open("paper2/tables.json").read()
_order = []
for _m in _re.finditer(r"\[(\d+)\]", _body + _tj):
    if _m.group(1) not in _order: _order.append(_m.group(1))
_mp = {o: str(i + 1) for i, o in enumerate(_order)}
_fix = lambda s: _re.sub(r"\[(\d+)\]", lambda m: "[" + _mp.get(m.group(1), "?" + m.group(1)) + "]", s)
_rl = [l for l in _refs.split("\n") if l.startswith("!ref ")]
_num = lambda l: _re.match(r"!ref \[(\d+)\]", l).group(1)
_keep = sorted([l for l in _rl if _num(l) in _mp], key=lambda l: int(_mp[_num(l)]))
print("refs kept", len(_keep), "dropped", [_num(l) for l in _rl if _num(l) not in _mp], "missing", [o for o in _order if o not in [_num(l) for l in _rl]])
open("paper2/paper.txt", "w").write(_fix(_body) + "# References\n" + "\n".join(_re.sub(r"^!ref \[(\d+)\]", lambda m: "!ref [" + _mp[m.group(1)] + "]", l) for l in _keep) + "\n")
open("paper2/tables.json", "w").write(_fix(_tj))
