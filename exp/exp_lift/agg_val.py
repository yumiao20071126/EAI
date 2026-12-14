"""Aggregate validation records (proj/results/exp_lift_val*.json) per (checkpoint, n_exec, condition) over the union of
evaluated val seeds (50000-50199). Duplicate seeds (same ckpt/n_exec/condition) keep the first record's outcome.

usage: python exp/exp_lift/agg_val.py [results_json ...]
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

files = sys.argv[1:] or [str(p) for p in sorted(Path("/home/qhhu/yushi/proj/results").glob("exp_lift_val*.json"))]
agg = defaultdict(dict)  # (ckpt, n_exec, te, cond) -> {seed: (success, steps)}
for f in files:
    recs = json.load(open(f))
    recs = recs if isinstance(recs, list) else [recs]
    for r in recs:
        lo, hi = r["seeds"]
        if not (50000 <= lo and hi < 50200):
            continue  # validation seeds only
        ti = r.get("train_info", {})
        key = (ti.get("ckpt"), ti.get("n_exec"), ti.get("temporal_ensemble"), r["condition"])
        for e in r.get("per_episode", []):
            agg[key].setdefault(e["seed"], (bool(e["success"]), e["steps"]))

rows = []
for (ck, ne, te, cond), d in agg.items():
    succ = [s for s, _ in d.values()]
    steps = [st for s, st in d.values() if s]
    seeds = sorted(d)
    rows.append((ck, ne, te, cond, sum(succ), len(succ), float(np.mean(steps)) if steps else float("nan"),
                 f"{seeds[0]}-{seeds[-1]}", [s for s in seeds if not d[s][0]]))
rows.sort(key=lambda r: (str(r[0]), str(r[1]), r[3]))
for ck, ne, te, cond, k, n, st, rng, fails in rows:
    print(f"{str(ck):70s} n_exec={ne} te={te} {cond:13s} {k:3d}/{n:3d} = {k / n:.3f}  avg_steps={st:6.1f}  "
          f"seeds {rng}  failed={fails}")
