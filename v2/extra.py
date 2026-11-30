import json, numpy as np
from analyze import load, ci
from nums import sig, rnd, civ
S = json.load(open("results/summary.json")); F = json.load(open("results/fit.json")); N = json.load(open("results/nums.json")); V = json.load(open("results/validate.json"))
X = {}
def cross(n0, r0, n1, r1): return float(np.exp(np.log(n0) + np.log(1 / r0) * np.log(n1 / n0) / np.log(r1 / r0)))
fg = F["frac_gt1"]
X["frac_text"] = f"at 80,000 and 90,000 satellites {int(round(8*fg['80000']))} of eight seeds already have *R* > 1, and at 100,000, {int(round(8*fg['100000']))} of eight."
X["slope_hi"] = f"{F['slopes']['90000-100000']:.0f}"
al, be = F["alpha"], F["beta"]; X["n_r025"] = rnd((-al + np.sqrt(al * al + 4 * be * 0.25)) / (2 * be), 1000)
X["t_collapse_200"] = f"{np.max([r['runaway'] for r in load('scan550_N200000')]):.0f}"
nc_ne = cross(100000, S["noej_N100000"]["R_eff"][0], 150000, S["noej_N150000"]["R_eff"][0])
X["noej_text"] = f"about {rnd(nc_ne, 1000)}, by interpolation between *R* = {sig(S['noej_N100000']['R_eff'][0])} at 100,000 and {sig(S['noej_N150000']['R_eff'][0])} at 150,000 satellites"
nc_rb = cross(300000, S["rb1_N300000"]["R_eff"][0], 400000, S["rb1_N400000"]["R_eff"][0])
X["rb1_text"] = f"about {rnd(nc_rb, 10000)} satellites (*R* = {sig(S['rb1_N300000']['R_eff'][0])} at 300,000 and {sig(S['rb1_N400000']['R_eff'][0])} at 400,000; all five histories at 500,000 collapse)"
X["rb1_short"] = f"about {rnd(nc_rb, 10000)}"
X["pk_frac"] = "30%"
X["ops_pk03"] = sig(S["ops_pk03"]["R_eff"][0] / S["scan550_N50000"]["R_eff"][0]); X["ops_pk01"] = sig(S["ops_pk01"]["R_eff"][0] / S["scan550_N50000"]["R_eff"][0])
X["rbd_50000"] = sig(S["scan550_N50000"]["r_BD"][0])
mf = S["scan550_N80000"]["man"][0] * 80000; X["man_fleet"] = sig(mf / 1e6, 2) + " million"; X["p_man"] = sig(S["scan550_N80000"]["cat_yr"][0] / mf, 1)
X["tau_alt_450"] = f"{V['derelict_alt_F110']['450']:.1f}"; X["tau_alt_700"] = f"{V['derelict_alt_F110']['700']:.0f}"
r = S["scan550_N50000"]["R_eff"][0]
ratio = lambda k: S[k]["R_eff"][0] / r
X["num_sentence"] = (f"Halving the time step to 5 days changes *R* by {100*(ratio('num_dt5')-1):+.0f}% and quartering it by {100*(ratio('num_dt2')-1):+.0f}%; super-particle count ({100*(ratio('num_sp100')-1):+.0f}% at 100, {100*(ratio('num_sp800')-1):+.0f}% at 800) "
    f"and ejecta release interval ({100*(ratio('num_ej1')-1):+.0f}% and {100*(ratio('num_ej6')-1):+.0f}%) have no resolvable effect. All of these are inside the seed interval of about ±27%. Altitude bin width shows a monotonic trend, "
    f"{100*(ratio('num_bin2')-1):+.0f}% at 2.5 km and {100*(ratio('num_bin10')-1):+.0f}% at 10 km. It is also inside the seed interval, but its direction is consistent, so a residual bias of order 15% toward low *R* at the 5 km baseline cannot be excluded. Spreading the shell over 20 km in altitude changes *R* by {100*(ratio('num_thick20')-1):+.0f}%.").replace("+-", "−").replace("-", "−")
L = load("legend"); e = [sum(v for k, v in r_["chan_exp"].items() if k in ("D-D", "D-Fc")) / 100 for r_ in L]; s_ = [r_["cat_post"] / 100 for r_ in L]
X["legend_rate"] = sig(np.mean(e)); X["legend_lo"] = sig(np.min(e)); X["legend_hi"] = sig(np.max(e)); X["legend_n"] = str(len(L)); X["legend_samp"] = f"{int(min(s_)*100)}–{int(max(s_)*100)}"
X["legend_sentence"] = f"The model is therefore a factor of {0.11/np.max(e):.0f} to {0.20/np.min(e):.0f} below LEGEND for this population. Part of the gap is expected, because the per-projectile energy test now prevents most of the 7,000 fragments from shattering a 900 kg object and the constructed population is smaller and more uniform than LEGEND's; part may be a real low bias."
# starmind supplementary table
rows = [["Cleared shells, variant", "Fleet target", "Outcome (runs)", "Year of collapse", "Catastrophic collisions / yr before collapse or over run"]]
def smrow(nm, lab, tgt):
    R_ = load(nm); col = [r_ for r_ in R_ if r_["runaway"] is not None]
    y0, y1 = (f"{2030 + min(r_['runaway'] for r_ in col):.0f}", f"{2030 + max(r_['runaway'] for r_ in col):.0f}") if col else ("–", "–"); yr = y0 if y0 == y1 else f"{y0}–{y1}"
    cy = np.mean([np.sum(r_["Y"]["cat"]) / (r_["runaway"] - 3 if r_["runaway"] else 47) for r_ in R_])
    rows.append([lab, tgt, (f"collapse {len(col)}/{len(R_)}" if col else f"no collapse {len(R_)}/{len(R_)}"), yr, sig(cy)]); return yr
X["smpk_p1_yr"] = smrow("smpk_phase1_hirel_bus", "High reliability, bus–bus, 10% of small hits disable", "199,880")
smrow("smpk_phase1_hirel_bus_noej", "Same, no ejecta", "199,880"); smrow("smpk_phase1_fccmin_env", "Baseline, bus–array, 10% of small hits disable", "199,880")
X["smpk_full_yr"] = smrow("smpk_full_hirel_bus", "All six groups: high reliability, bus–bus, 10% disable", "1,000,000")
env_rows = [["Satellites in the two groups below 600 km", "Baseline reliability, array contact counted", "Baseline, bus contact only", "High reliability, array contact counted", "High reliability, bus contact only"]]
def cell(nm):
    R_ = load(nm)
    if not R_: return "–"
    col = [r_ for r_ in R_ if r_["runaway"] is not None]
    if len(col) == 0: return f"stable; {sig(np.mean([np.sum(r_['Y']['cat']) / 47 for r_ in R_]))} / yr"
    return f"runs away in {len(col)} of {len(R_)}"
for tot in (5000, 10000, 20000, 30000, 40000, 50000, 100000):
    env_rows.append([f"{tot:,}"] + [cell(f"smcap_{tot}_{v}") for v in ("fccmin_env", "fccmin_bus", "hirel_env", "hirel_bus")])
X["smcap20_cat"] = sig(np.mean([np.sum(r_["Y"]["cat"]) / 47 for r_ in load("smcap_20000_hirel_bus")]))
T = json.load(open("paper/tables_auto.json")); T["t9"] = dict(widths=[3600, 1100, 1700, 1200, 1760], rows=rows); T["t10"] = dict(widths=[1800, 1900, 1900, 1900, 1860], rows=env_rows); json.dump(T, open("paper/tables_auto.json", "w"), ensure_ascii=False)
yrs = [2030 + r_["runaway"] for nm in S if nm.startswith(("sm_", "smne_")) for r_ in load(nm)]; X["sm_yr_lo"] = f"{min(yrs):.0f}"; X["sm_yr_hi"] = f"{max(yrs):.0f}"
p1 = [2030 + r_["runaway"] for nm in S if nm.startswith(("sm_phase1", "smne_phase1")) for r_ in load(nm)]; X["sm_p1_lo"] = f"{min(p1):.0f}"; X["sm_p1_hi"] = f"{max(p1):.0f}"
fu = [2030 + r_["runaway"] for nm in S if nm.startswith(("sm_full", "smne_full")) for r_ in load(nm)]; X["sm_fu_lo"] = f"{min(fu):.0f}"; X["sm_fu_hi"] = f"{max(fu):.0f}"
fa = [max(r_["Y"]["NA"]) for nm in S if nm.startswith(("sm_phase1", "smne_phase1")) for r_ in load(nm)]; X["sm_p1_fleet"] = f"{rnd(min(fa),1000)} to {rnd(max(fa),1000)}"
fb = [max(r_["Y"]["NA"]) for nm in S if nm.startswith(("sm_full", "smne_full")) for r_ in load(nm)]; X["sm_fu_fleet"] = f"{rnd(min(fb),1000)} to {rnd(max(fb),1000)}"
X["t3"] = dict(widths=[3000, 2200, 2400, 1760], rows=[
 ["Check", "This work", "Reference", "Source"],
 ["Kernel K̂(53°, 53°)", N["k5353"], "0.85 ± 0.02 brute force", "kernel.py"],
 ["Kernel K̂(30°, 97.7°)", "1.03", "1.00 ± 0.03 brute force", "kernel.py"],
 ["Trackable fragments, 270 kg event", "341", "341.7", "SBM [3]"],
 ["Derelict decay from 550 km, Starlink class", f"{N['tau200']}–{N['tau70']} yr over F10.7 200–70", "1–5 yr observed", "operational experience"],
 ["Station-keeping Δv at 550 km", f"{N['dv70']}–{N['dv200']} m/s/yr over F10.7 70–200", "2–25 m/s/yr", "operational experience"],
 ["Fragment lifetime, e = 0.03, vs circular-rate formula", f"{N['kh_003']}× longer", "orbit-averaged theory", "King-Hele [42]"],
 ["Legacy population, catastrophic collisions / yr", f"{X['legend_rate']} expected ({X['legend_n']} seeds)", "0.11–0.20", "LEGEND [8]"]])
json.dump(X, open("paper/extra.json", "w"), indent=1, ensure_ascii=False); print(json.dumps(X, indent=0, ensure_ascii=False)[:5000])
for r_ in rows: print(" | ".join(r_))
