"""Per-iteration validation table (information only, no selection) from exp/r2_lift/<run>/dagger_log.json."""
import json
import sys
from pathlib import Path

ROOT = Path("/home/qhhu/yushi/proj/exp/r2_lift")
runs = sys.argv[1:] or ["s0", "s1"]
print("| run | iter | beta | collected (succ) | train frames / eps | train steps | val nominal (50000-50099) | "
      "val real_perturb | collect / train / val time (min) |")
print("|---|---|---|---|---|---|---|---|---|")
for run in runs:
    p = ROOT / run / "dagger_log.json"
    if not p.exists():
        continue
    for r in sorted(json.load(open(p)), key=lambda r: r["iter"]):
        c, t, v = r.get("collect", {}), r.get("train", {}), r.get("val", {})
        def fmt(cond):
            x = v.get(cond)
            if not x:
                return "-"
            st = x.get("avg_steps_success")
            return f"{x['successes']}/{x['episodes']}" + (f" ({st:.1f})" if st is not None else "")
        print(f"| {run} | {r['iter']} | {r['beta']:.2f} | {c.get('episodes')} ({c.get('success_rate', 0):.2f}) | "
              f"{t.get('frames', '-')} / {t.get('episodes', '-')} | {t.get('steps', 'skipped' if t.get('skipped') else '-')} | "
              f"{fmt('nominal')} | {fmt('real_perturb')} | "
              f"{r.get('collect_time_s', 0) / 60:.1f} / {r.get('train_time_s', 0) / 60:.1f} / {r.get('eval_time_s', 0) / 60:.1f} |")
