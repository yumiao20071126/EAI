"""Print a compact table of records in proj/results/<name>.json (default exp_stack_val)."""
import json
import sys
from pathlib import Path

names = sys.argv[1:] or ["exp_stack_val"]
for name in names:
    p = Path("/home/qhhu/yushi/proj/results") / f"{name}.json"
    if not p.exists():
        print(f"{name}: missing")
        continue
    recs = json.load(open(p))
    recs = recs if isinstance(recs, list) else [recs]
    print(f"== {name} ({len(recs)} records)")
    for r in recs:
        ti = r.get("train_info", {}) or {}
        ck = ti.get("ckpt", "")
        ck = "/".join(Path(ck).parts[-3:]) if ck else ""
        avg = r.get("avg_steps_success")
        print(f"{r['method']:<28} {r['condition']:<13} seeds {r['seeds'][0]}-{r['seeds'][1]} "
              f"{r['successes']:>3}/{r['episodes']:<3} = {r['success_rate']:.2f}  avg_steps {avg if avg is None else round(avg, 1)}"
              f"  n_exec={ti.get('n_exec')}  {ck}  wall={r.get('wall_time_s', 0):.0f}s  {r.get('notes', '')[:60]}")
