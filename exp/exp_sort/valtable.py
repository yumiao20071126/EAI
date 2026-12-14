"""Print the validation table (k/n, avg steps) from proj/results/<name>.json records (val seeds only)."""
import json
import sys
from collections import OrderedDict

names = sys.argv[1:] or ["exp_sort_val"]
rows = OrderedDict()
for name in names:
    recs = json.load(open(f"/home/qhhu/yushi/proj/results/{name}.json"))
    recs = recs if isinstance(recs, list) else [recs]
    for r in recs:
        if r["seeds"][0] >= 100000:
            continue  # never mix test records in here
        ti = r.get("train_info", {}) or {}
        ex = (r.get("eval_config") or {})
        key = (r["method"], ti.get("ckpt"), ex.get("n_exec"), ex.get("temporal_ensemble"))
        rows.setdefault(key, []).append(r)
print(f"{'method':38s} {'ckpt':52s} {'nexec':5s} {'condition':12s} {'seeds':13s} {'k/n':>8s} {'rate':>6s} {'steps':>6s}")
for key, rs in rows.items():
    for r in rs:
        st = r["avg_steps_success"]
        print(f"{key[0][:38]:38s} {str(key[1])[-52:]:52s} {str(key[2]):5s} {r['condition']:12s} "
              f"{r['seeds'][0]}-{r['seeds'][1]:<7d} {r['successes']:>3d}/{r['episodes']:<4d} {r['success_rate']:6.3f} "
              f"{(f'{st:.1f}' if st else '-'):>6s}")
