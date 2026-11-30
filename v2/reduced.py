"""Part II reduced model: R = r_BB + r_BD r_DB with
   r_BB = b N s2,  r_BD = d N s2 pk,  r_DB = c0 + tau_D N s2e [(1-eta) g + h phi tau_D]
   s2 = (r_bus/2)^2 (bus cross-section), s2e = same for sat-on-sat here; phi = gamma_f + (1-p)/L.
Fit on a training set, test on held-out cases."""
import json, numpy as np
from scipy.optimize import least_squares
S = json.load(open("results/summary.json")); V = json.load(open("results/validate.json"))
L = 7.0
def case(nm, N, eta=0.99, p=0.95, gf=0.005, rb=2.0, pk=1.0, tag=None):
    d = S[nm]
    if d is None or d["runaway"] > 0: return None
    return dict(nm=nm, N=N, eta=eta, p=p, gf=gf, rb=rb, pk=pk, tau=d["tau"][0], R=d["R_eff"][0], bb=d["r_BB"][0], bd=d["r_BD"][0], db=d["r_DB"][0], lo=d["R_eff"][1], hi=d["R_eff"][2])
train = [case(f"scan550_N{n}", n) for n in (1000, 3000, 10000, 20000, 30000, 50000)] + [case("ops_eta90", 50000, eta=0.90), case("ops_fail2", 50000, gf=0.02)]
test = [case("ops_eta999", 50000, eta=0.999), case("ops_pmd85", 50000, p=0.85), case("ops_pmd99", 50000, p=0.99), case("ops_fail02", 50000, gf=0.002),
        case("ops_pess", 50000, eta=0.90, p=0.85, gf=0.02), case("ops_excel", 50000, eta=0.999, p=0.99, gf=0.002), case("ops_rbus1", 50000, rb=1.0),
        case("ops_pk03", 50000, pk=0.3), case("ops_pk01", 50000, pk=0.1), case("ops_darea25", 50000), case("ops_darea6", 50000),
        case("scan550_N60000", 60000), case("scan550_N70000", 70000), case("scan550_N80000", 80000),
        case("rb1_N100000", 100000, rb=1.0), case("rb1_N150000", 150000, rb=1.0), case("rb1_N200000", 200000, rb=1.0), case("rb1_N300000", 300000, rb=1.0)]
train = [c for c in train if c]; test = [c for c in test if c]
def model(q, c):
    b, d, c0, g, h, b1, b2 = np.exp(q); s2 = (c["rb"] / 2) ** 2; phi = c["gf"] + (1 - c["p"]) / L
    bb = c["N"] * s2 * (b + b1 * (1 - c["eta"]) + b2 * phi * c["tau"]); bd = d * c["N"] * s2 * c["pk"]; db = c0 * s2 + c["tau"] * c["N"] * s2 * ((1 - c["eta"]) * g + h * phi * c["tau"])
    return bb, bd, db
def resid(q):
    r = []
    for c in train:
        bb, bd, db = model(q, c); r += [np.log(bb / c["bb"]), np.log(bd / c["bd"]), np.log(db / c["db"])]
    return r
q = least_squares(resid, np.log([1.5e-6, 8e-4, 2e-5, 1e-7, 1e-6, 5e-5, 2e-5])).x
P = dict(zip("b d c0 g h b1 b2".split(), np.exp(q)))
rows = []
for grp, cs in (("train", train), ("test", test)):
    for c in cs:
        bb, bd, db = model(q, c); Rm = bb + bd * db
        rows.append(dict(grp=grp, nm=c["nm"], N=c["N"], sim=c["R"], lo=c["lo"], hi=c["hi"], mod=Rm, ratio=Rm / c["R"], bb=(bb, c["bb"]), bd=(bd, c["bd"]), db=(db, c["db"]), tau=c["tau"]))
        print(f"{grp:5s} {c['nm']:18s} sim {c['R']:.3f} [{c['lo']:.3f},{c['hi']:.3f}] model {Rm:.3f} ratio {Rm/c['R']:.2f} | bb {bb:.3f}/{c['bb']:.3f} bd {bd:.1f}/{c['bd']:.1f} db {db:.2e}/{c['db']:.2e} tau {c['tau']:.2f}")
t = [r for r in rows if r["grp"] == "test"]
print(P, "test rms log-ratio", np.sqrt(np.mean([np.log(r["ratio"]) ** 2 for r in t])), "inside CI", sum(r["lo"] <= r["mod"] <= r["hi"] for r in t), "/", len(t))
extra = [case("ops_F110", 50000), case("ops_F150", 50000), case("ops_F200", 50000)] + [case(f"alt_h{h}_N{n}", n) for h in (450, 500, 600) for n in (10000, 30000, 100000)]
print("--- cases where only tau_D is supplied (tests what the model lacks: fragment lifetime)")
for c in [e for e in extra if e]:
    bb, bd, db = model(q, c); print(f"{c['nm']:18s} sim {c['R']:.3f} model {bb+bd*db:.3f} ratio {(bb+bd*db)/c['R']:.2f} | bb {bb:.3f}/{c['bb']:.3f} bd {bd:.1f}/{c['bd']:.1f} db {db:.2e}/{c['db']:.2e} tau {c['tau']:.2f}")
json.dump(dict(P={k: float(v) for k, v in P.items()}, rows=rows, rms=float(np.sqrt(np.mean([np.log(r["ratio"]) ** 2 for r in t]))), inside=int(sum(r["lo"] <= r["mod"] <= r["hi"] for r in t)), ntest=len(t)), open("results/reduced.json", "w"), indent=1, default=float)
