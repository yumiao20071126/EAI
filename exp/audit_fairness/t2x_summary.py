"""Step-limit sensitivity: officially FAILED test episodes re-run with 2x max_steps (analysis only)."""
import glob, json, os
OUT = "/home/qhhu/yushi/proj/exp/audit_fairness/out/"
MS = {"lift": 300, "stack": 400, "sort": 600}
print(f"{'cell':46s} official fails | succeed only after the official limit | succeed BEFORE limit (non-repro) | still fail at 2x")
for f in sorted(glob.glob(OUT + "t2x_*.json")):
    tag = os.path.basename(f)[4:-5]
    task = tag.split("_")[0]
    eps = [e for e in json.load(open(f))["episodes"] if "error" not in e]
    late = [e for e in eps if e["success"] and e["steps"] > MS[task]]
    early = [e for e in eps if e["success"] and e["steps"] <= MS[task]]
    still = [e for e in eps if not e["success"]]
    print(f"{tag:46s} {len(eps):3d} | {len(late):3d} (median steps {sorted(e['steps'] for e in late)[len(late)//2] if late else '-'}) | {len(early):3d} | {len(still):3d}")
