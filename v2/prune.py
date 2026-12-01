"""Drop runs that were stopped (they are rerun under the current stop rule)."""
import json, glob, sys
tot = 0
for f in sorted(glob.glob("results/*.json")):
    d = json.load(open(f))
    if not (isinstance(d, dict) and "runs" in d): continue
    keep = [r for r in d["runs"] if r["runaway"] is None]
    if len(keep) < len(d["runs"]):
        print(f, len(d["runs"]) - len(keep)); tot += len(d["runs"]) - len(keep)
        d["runs"] = keep; json.dump(d, open(f, "w"))
print("dropped", tot)
