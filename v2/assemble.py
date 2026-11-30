import json, re, sys
N = json.load(open("results/nums.json")); X = json.load(open("paper/extra.json")) if __import__("os").path.exists("paper/extra.json") else {}
N.update(X); N.update(json.load(open("paper/manual.json")))
txt = open("paper/part1.txt").read() + "\n" + open("paper/part2.txt").read()
for _ in range(3):
    for k, v in N.items(): txt = txt.replace("{{" + k + "}}", str(v))
missing = sorted(set(re.findall(r"\{\{(\w+)\}\}", txt)))
if missing: print("MISSING:", missing)
open("paper/paper.txt", "w").write(txt)
T = json.load(open("paper/tables_static.json")); T.update(json.load(open("paper/tables_auto.json")))
if "t3" in X: T["t3"] = X["t3"]
import os
if os.path.exists("results/bench.json"):
    Bq = json.load(open("results/bench.json")); r3 = lambda x: f"{round(x, -3):,.0f}"
    T["t3"]["rows"] += [["Runaway number, no avoidance, 550 km, F10.7 = 130", r3(Bq["kam_static130_threshold"]) + " satellites", r3(Bq["kam_analytic"]["F130"]["sim_params"]) + " (formula, our fragments); " + r3(Bq["kam_analytic"]["F130"]["lewis_params"]) + " (fragments of [48])", "Kessler and Anz-Meador [47]"],
                        ["Uncontrolled 30 km shell, 3,620 satellites, 300 m²: collisions / yr", f"{Bq['crash']['ours_per_yr']:.0f}", f"{Bq['crash']['thiele_per_yr']:.0f}", "Thiele et al. [38]"]]
json.dump(T, open("paper/tables.json", "w"), ensure_ascii=False)
print("ok", len(txt))

# ---- renumber references by first appearance
body, refs = txt.split("# References\n")
tj = json.dumps(T, ensure_ascii=False)
order = []
for m in re.finditer(r"\[(\d+)\]", body + tj):
    if m.group(1) not in order: order.append(m.group(1))
# tables appear inside body flow; approximate order: body first, then any table-only citations
mp = {old: str(i + 1) for i, old in enumerate(order)}
fix = lambda s: re.sub(r"\[(\d+)\]", lambda m: "[" + mp.get(m.group(1), "?" + m.group(1)) + "]", s)
rl = [l for l in refs.split("\n") if l.startswith("!ref ")]
keep = sorted([l for l in rl if re.match(r"!ref \[(\d+)\]", l).group(1) in mp], key=lambda l: int(mp[re.match(r"!ref \[(\d+)\]", l).group(1)]))
dropped = [re.match(r"!ref \[(\d+)\]", l).group(1) for l in rl if re.match(r"!ref \[(\d+)\]", l).group(1) not in mp]
missing_ref = [o for o in order if o not in [re.match(r"!ref \[(\d+)\]", l).group(1) for l in rl]]
txt = fix(body) + "# References\n" + "\n".join(re.sub(r"^!ref \[(\d+)\]", lambda m: "!ref [" + mp[m.group(1)] + "]", l) for l in keep) + "\n"
open("paper/paper.txt", "w").write(txt); open("paper/tables.json", "w").write(fix(tj))
print("refs:", len(keep), "uncited dropped:", dropped, "cited without entry:", missing_ref)
