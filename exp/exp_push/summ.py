"""Summarize exp_push val records: python exp/exp_push/summ.py <results-name> [method-substring]"""
import json, sys
from collections import defaultdict
name = sys.argv[1]
flt = sys.argv[2] if len(sys.argv) > 2 else ""
recs = json.load(open(f"/home/qhhu/yushi/proj/results/{name}.json"))
recs = recs if isinstance(recs, list) else [recs]
rows = defaultdict(dict)
for r in recs:
    if flt and flt not in r["method"]:
        continue
    key = (r["method"], tuple(r["seeds"]))
    rows[key][r["condition"]] = r
for (m, seeds), d in rows.items():
    cells = []
    tot_k = tot_n = 0
    for c in ("nominal", "real_perturb", "hard_perturb"):
        if c in d:
            r = d[c]
            a = r["avg_steps_success"]
            cells.append(f"{c[:4]} {r['successes']}/{r['episodes']} ({a:.1f})" if a else f"{c[:4]} {r['successes']}/{r['episodes']}")
            if c != "hard_perturb":
                tot_k += r["successes"]; tot_n += r["episodes"]
    print(f"{m:45s} {seeds[0]}-{seeds[1]}  " + "  ".join(cells) + f"   sum {tot_k}/{tot_n}")
