"""Print the A/B table from <arm>/dagger_log.json (val seeds 50000-50099, both conditions per iteration)."""
import json
import sys
from pathlib import Path

root = Path("/home/qhhu/yushi/proj/exp/teacher_v2")
arms = sys.argv[1:] or sorted(p.name for p in root.glob("ab_*") if (p / "dagger_log.json").exists())
print("| arm | iter | collected (succ rate) | train frames | val nominal | val real_perturb | sum |")
print("|---|---|---|---|---|---|---|")
for arm in arms:
    p = root / arm / "dagger_log.json"
    if not p.exists():
        continue
    for r in sorted(json.load(open(p)), key=lambda r: r["iter"]):
        v = r.get("val", {})
        n = v.get("nominal", {})
        rp = v.get("real_perturb", {})
        tr = r.get("train", {})
        c = r.get("collect", {})
        tot = (n.get("successes") or 0) + (rp.get("successes") or 0)
        print(f"| {arm} | {r['iter']} | {c.get('episodes')} eps ({c.get('success_rate', 0):.2f}) | {tr.get('frames', '-')} | "
              f"{n.get('successes')}/{n.get('episodes')} | {rp.get('successes')}/{rp.get('episodes')} | {tot}/200 |")
