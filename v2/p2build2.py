"""Builds Part II (avoidance at scale + governor): numbers, tables, reference renumbering -> paper2/paper.txt, paper2/tables.json."""
import json, re, runpy, io, contextlib, numpy as np
with contextlib.redirect_stdout(io.StringIO()):
    ns = runpy.run_path("p2build.py")                       # governor tables (t1, t2, t5) and numbers
N, T0, sig, rnd = dict(ns["N"]), ns["T"], ns["sig"], ns["rnd"]
A = json.load(open("results/avoid.json")); c = A["calib"]; b = c["r5_bg"]; T = {k: T0[k] for k in ("t1", "t2", "t5")}
for row in T["t5"]["rows"]: row[1] = row[1].replace("both, on-board inputs (5% error)", "both, inputs in error by 5%").replace("both, on-board inputs (20% error)", "both, inputs in error by 20%")
pc = lambda x, d=1: f"{100*x:.{d}f}"
N.update(M0="41", sig0=f"{round(b['sigma'], -1):.0f}", eta0=pc(b["eta"]), dstar0=f"{b['dstar']/1e3:.1f}", n550=f"{A['n10_550_per_km3']*1e8:.1f} × 10⁻⁸",
         sig_x2=f"{round(c['r5_bg_x2']['sigma'], -1):.0f}", sig_lo=f"{round(c['r5_bg_x4']['sigma'], -1):.0f}", eta_x2=pc(c["r5_bg_x2"]["eta"]), eta_hi=pc(c["r5_bg_x4"]["eta"], 2), eta_r3=pc(c["r3_bg"]["eta"]),
         mpc=f"{round(b['man_per_coll'], -4):,.0f}", blind3e7=f"{A['blind_sigma']['3e-07']/1e3:.1f}", blind1e4=f"{round(A['blind_sigma']['0.0001'], -1):.0f}",
         com_sr=f"{A['comspoc_single']['sig_over_r']:.0f}", com_sig=f"{round(5*A['comspoc_single']['sig_over_r'], -1):.0f}", com_3e7=pc(A["comspoc_lognormal"]["eta_3e7"], 0))
S = {s["N"]: s for s in A["scaling"]}
N.update(M50=f"{S[50000]['M']:.0f}", M100=f"{S[100000]['M']:.0f}", tot100=f"{S[100000]['total']/1e6:.0f}", casc100=f"{365.25/S[100000]['M']:.1f}",
         sf_cat=f"{round(A['second_fleet']['10000']['catalogue'], -1):,.0f}", sf_100=f"{A['second_fleet']['10000']['shared_100m']:.0f}", sf_30=f"{A['second_fleet']['10000']['shared_30m']:.0f}")
st = A["stale"]; kk = list(st.keys())
N.update(st48=pc(st[kk[0]]["40"], 0), st16=pc(st[kk[1]]["40"], 0), st1=pc(st[kk[2]]["40"]), st5m=pc(st[kk[3]]["40"], 2), st16_200=pc(st[kk[1]]["200"], 0),
         lat1_40=f"{A['latency_for_1pct']['40']:.1f}", lat1_200=f"{60*A['latency_for_1pct']['200']:.0f}", lat1_400=f"{60*A['latency_for_1pct']['400']:.0f}")
d = A["dodge"]
N.update(dod_one=pc(d["one"]["retired"]), dod_both=pc(d["both_independent"]["retired"], 0), dod_p9=pc(d["plans_q0.9"]["retired"], 0), dod_p5=pc(d["plans_q0.5"]["retired"], 0))
L = A["storm"]["lead_h_to_blind"]; ks_ = list(L.keys())
N.update(storm_sat1=f"{L[ks_[0]]['1.0']:.0f}", storm_sat4=f"{L[ks_[0]]['4.0']:.0f}", storm_frag1=f"{L[ks_[2]]['1.0']:.0f}", storm_frag=f"{L[ks_[2]]['4.0']:.0f}")
p1 = A["part1_eta"]; aa = A["aa"]; ar = A["aa_required"]
N.update(R90=f"{p1['0.90']['R']:.2f}", R99=f"{p1['0.99']['R']:.2f}", R999=f"{p1['0.999']['R']:.2f}", cat90=f"{p1['0.90']['cat_yr']:.1f}", cat99=f"{p1['0.99']['cat_yr']:.2f}", cat999=f"{p1['0.999']['cat_yr']:.2f}",
         aa_10_10=f"{aa['10000_10000']['unavoided_per_yr']:.0f}", aa_50_50=f"{round(aa['50000_50000']['unavoided_per_yr'], -1):,.0f}", aa_f_10=pc(ar["10000_10000"]["max_missed"], 2), aa_f_50=pc(ar["50000_50000"]["max_missed"], 3),
         aa_lat10=f"{ar['10000_10000']['max_latency_min']:.0f}", aa_lat=f"{60*ar['50000_50000']['max_latency_min']:.0f}")
th = A["thiele_flux"]; cth = c["r5_thiele"]
N.update(th_rate=f"{th['per_sat_per_yr_within_1km']:.0f}", th_ratio=f"{th['ratio_to_bg']:.0f}", th_sig=f"{round(cth['sigma'], -1):.0f}", th_eta=pc(cth["eta"], 2), stg_sig=f"{round(A['staged']['first']['sigma_6h'], -1):.0f}",
         dod3_one=pc(A["dodge_sigma3km"]["one"]["retired"], 0), dod3_both=pc(A["dodge_sigma3km"]["both_independent"]["retired"], 0),
         sep5=f"{round(A['separation']['s2.0_d5'], -1):,.0f}", sep10=f"{A['separation']['s2.0_d10']:.0f}", tr_n=f"{round(A['transit']['50000']['in_band'], -1):.0f}", tr_c=f"{A['transit']['50000']['unavoided']:.1f}", tr_f=f"{100*A['transit']['50000']['max_missed']:.0f}")
# ---- tables
T["tE"] = dict(widths=[3300, 4000, 2060], rows=[["What is reported", "Figure", "Source"],
    ["Starlink avoidance manoeuvres, six months to May 2026", "207,152; 36 per satellite-year (first generation), 46 (second); threshold 3 in 10 million", "[3]"],
    ["The same, three earlier half-years", "50,666; 144,404; 148,696", "[3]"],
    ["Manoeuvring satellites of other operators met by Starlink in 2026", "about 650, of which about half publish trajectories", "[4]"],
    ["Conjunctions within four hours of an unannounced manoeuvre, six months", "about 164,000", "[4]"],
    ["Close approaches after unannounced manoeuvres or deployments", "57 m (late 2025; predicted 9 km until five hours before); 134 m (August 2026; too late to move); 200 m (December 2025)", "[4], [5]"],
    ["Time for an automated system to share and screen a plan through the public service", "16 hours (screening every 8 hours)", "[6]"],
    ["Chains of manoeuvres inside one fleet set off by one outside object", "22 and 27 in two examples; up to 41", "[10]"],
    ["Share of collision risk retired by a typical operator", "7% at a threshold of 1 in 10,000; about 75% at 1 in a million, or with data ten times better", "[13]"],
    ["Storm of May 2024", "thousands of satellites manoeuvring within hours; forecasts poor one day ahead", "[11]"],
    ["Right-of-way rules between manoeuvrable satellites", "proposed and compared in simulation; none in force", "[8], [17]"]])
T["tC"] = dict(widths=[1500, 2300, 1400, 1400, 1300, 1460], rows=[["Combined radius", "Density of objects met", "Implied σ", "Act inside", "Share retired η", "Manoeuvres per collision avoided"]] +
    [[f"{c[k]['r']:.0f} m", {"bg": "Part I background", "bg_x2": "twice that", "bg_x4": "four times", "thiele": "six times (upper bound)"}[k.split("_", 1)[1]], f"{round(c[k]['sigma'], -1):.0f} m", f"{c[k]['dstar']/1e3:.2f} km", pc(c[k]["eta"], 2 if c[k]["eta"] > 0.9985 else 1) + "%", f"{round(c[k]['man_per_coll'], -3):,.0f}"]
     for k in ("r3_bg", "r3_bg_x2", "r3_bg_x4", "r3_thiele", "r5_bg", "r5_bg_x2", "r5_bg_x4", "r5_thiele", "r8_bg", "r8_bg_x2", "r8_bg_x4", "r8_thiele")])
sf = A["second_fleet"]
T["tS"] = dict(widths=[2600, 1500, 1800, 1700, 1760], rows=[["Fleet in the shell", "Derelicts present", "Manoeuvres per satellite per year", "Fleet total per year", "Days out of slot at which manoeuvres sustain themselves"]] +
    [[f"{s['N']:,}", f"{round(s['derelicts'], -1):,.0f}", f"{s['M']:.0f}", f"{s['total']/1e6:.1f} million", f"{365.25/s['M']:.1f}"] for s in A["scaling"]] +
    [[f"Added by a second fleet of {int(k):,}, known to:", "", "", "", ""] for k in ("10000",)] +
    [["   catalogue accuracy", "–", f"{round(sf['10000']['catalogue'], -1):,.0f}", "–", "–"], ["   100 m (trajectories exchanged)", "–", f"{sf['10000']['shared_100m']:.0f}", "–", "–"], ["   30 m", "–", f"{sf['10000']['shared_30m']:.0f}", "–", "–"]])
fp = lambda x: (f"{100*x:.0f}%" if x >= 0.095 else f"{100*x:.1f}%" if x >= 0.0095 else f"{100*x:.2f}%")
T["tL"] = dict(widths=[3800, 1300, 1300, 1300, 1300], rows=[["How the plan reaches the other party", "40 manoeuvres a year", "100", "200", "400"]] + [[k] + [fp(st[k][m]) for m in ("40", "100", "200", "400")] for k in kk] +
    [["Delay that keeps the stale share at 1%"] + [(f"{A['latency_for_1pct'][m]:.1f} h" if A["latency_for_1pct"][m] >= 1 else f"{60*A['latency_for_1pct'][m]:.0f} min") for m in ("40", "100", "200", "400")]])
dn = [("none", "Neither moves"), ("one", "One moves, by rule"), ("both_same_data", "Both move, on the same data"), ("both_independent", "Both move, each on its own data, no rule"), ("plans_q1.0", "Second sees the first one's plan every time"), ("plans_q0.9", "Second sees the plan 9 times in 10"), ("plans_q0.5", "Second sees the plan half the time")]
T["tD"] = dict(widths=[5000, 2200, 2160], rows=[["Who acts, and on what", "Collisions prevented", "Collisions remaining"]] + [[lab, f"{max(0, 100*d[k]['retired']):.1f}%" if k != "none" else "0%", f"{min(100, 100*d[k]['residual']):.1f}%" if k != "none" else "100%"] for k, lab in dn])
tb = A["storm"]["table"]; fd = lambda x: f"{x:,.0f} m" if x < 1e3 else f"{x/1e3:,.1f} km"
T["tW"] = dict(widths=[3000, 1500, 1500, 1500, 1860], rows=[["Object", "Density wrong by 20%", "By a factor of 2", "By a factor of 5", "Drift after 24 h, factor of 2"]] +
    [[k.replace(" (", ", ").rstrip(")"), f"{L[k]['0.2']:.0f} h", f"{L[k]['1.0']:.0f} h", f"{L[k]['4.0']:.0f} h", fd(tb[k]["eps1.0_t24"])] for k in ks_])
fa = lambda x: f"{x:,.0f}" if x >= 10 else f"{x:.1f}" if x >= 1 else f"{x:.2f}" if x >= 0.01 else f"{x:.3f}"
rows = [["Part I simulator, 100,000 satellites", "η = 90%", "η = 99%", "η = 99.9%", ""], ["Reproduction number R", N["R90"], N["R99"], N["R999"], ""], ["Catastrophic collisions per year", N["cat90"], N["cat99"], N["cat999"], ""],
        ["Two fleets in one 30 km band", "nothing avoided", "half missed", "1% missed", "0.1% missed"]]
for k, lab in (("10000_1000", "10,000 and 1,000"), ("10000_10000", "10,000 and 10,000"), ("50000_10000", "50,000 and 10,000"), ("50000_50000", "50,000 and 50,000")):
    rows.append([lab + ": collisions per year", fa(aa[k]["unavoided_per_yr"]), fa(aa[k]["missed"]["0.5"]), fa(aa[k]["missed"]["0.01"]), fa(aa[k]["missed"]["0.001"])])
sp = A["separation"]; tr = A["transit"]["50000"]
for lab, v in (("50,000 and 50,000, shells 5 km apart (2 km spread)", sp["s2.0_d5"]), ("the same, 10 km apart", sp["s2.0_d10"]), ("the same, 20 km apart", sp["s2.0_d20"]), (f"50,000 and the {tr['in_band']:.0f} satellites of another fleet in transit", tr["unavoided"])):
    rows.append([lab + ": collisions per year"] + [fa(v * f) if v * f >= 0.0005 else "0" for f in (1, 0.5, 0.01, 0.001)])
T["tP"] = dict(widths=[3600, 1500, 1400, 1400, 1460], rows=rows)
T["tB2"] = dict(widths=[1700, 4300, 3360], rows=[["Who", "What", "Why (section)"],
    ["Ground segment, all operators", "Publish every planned manoeuvre before it is flown; screen and return results in minutes, not hours; treat a published plan as binding", "The share of out-of-date paths is 1 − exp(−ML); the delay allowed falls as traffic rises (4.2)"],
    ["Operators, by agreement or regulation", "A default right of way that both parties apply without negotiating", "Without one, two dodging satellites prevent fewer than half the collisions (4.3)"],
    ["Satellite", "Observe the other object in the final hours; be able to manoeuvre late or turn edge-on; know when uncertainty is too large for a probability and fall back to a distance rule", "Plans fail without measurement (4.2); in storms only the last hours count (4.4)"],
    ["Operators of different fleets", "Do not share an altitude band unless trajectories are exchanged to tens of metres and within minutes", "Load and missed collisions between fleets (4.1, 5)"],
    ["Fleet operator", "Evaluate the reduced model daily; adopt the protective attitude and hold replacement launches at its thresholds", "Capacity follows the solar cycle (6)"],
    ["Regulator", "Require the expected manoeuvre rate and the plan-sharing delay to be stated in the application", "Both follow from fleet size and failure rate (4.1, 4.2)"]])
txt = open("paper2/p2.txt").read()
for k, v in N.items(): txt = txt.replace("{{" + k + "}}", str(v))
print("missing", set(re.findall(r"\{\{(\w+)\}\}", txt)))
body, refs = txt.split("# References\n"); tj = json.dumps(T, ensure_ascii=False); order = []
for m in re.finditer(r"\[(\d+)\]", body + tj):
    if m.group(1) not in order: order.append(m.group(1))
mp = {o: str(i + 1) for i, o in enumerate(order)}; fix = lambda s: re.sub(r"\[(\d+)\]", lambda m: "[" + mp.get(m.group(1), "?" + m.group(1)) + "]", s)
rl = [l for l in refs.split("\n") if l.startswith("!ref ")]; num = lambda l: re.match(r"!ref \[(\d+)\]", l).group(1)
keep = sorted([l for l in rl if num(l) in mp], key=lambda l: int(mp[num(l)]))
print("refs", len(keep), "dropped", [num(l) for l in rl if num(l) not in mp], "no entry", [o for o in order if o not in [num(l) for l in rl]])
open("paper2/paper.txt", "w").write(fix(body) + "# References\n" + "\n".join(re.sub(r"^!ref \[(\d+)\]", lambda m: "!ref [" + mp[m.group(1)] + "]", l) for l in keep) + "\n")
open("paper2/tables.json", "w").write(fix(tj))
