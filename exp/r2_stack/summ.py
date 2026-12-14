"""Per-iteration summary of the r2_stack runs (reads dagger_log.json + ckpt config.json + collect_summary.json)."""
import json
import sys
from pathlib import Path

D = Path("/home/qhhu/yushi/proj/exp/r2_stack")


def row(run, r):
    i = r["iter"]
    cs = json.load(open(D / run / "data" / f"iter{i}" / "collect_summary.json"))
    cfgp = D / run / "ckpt" / f"iter{i}" / "config.json"
    meta = json.load(open(cfgp))["meta"] if cfgp.exists() else {}
    tr = r.get("train", {})
    v = r.get("val", {})
    def vv(c):
        x = v.get(c)
        if not x:
            return "-"
        st = x.get("avg_steps_success")
        return f"{x['successes']}/{x['episodes']} ({st:.1f})" if st else f"{x['successes']}/{x['episodes']}"
    c = r["collect"]
    return (f"| {run} | {i} | {r['beta']:.2f} | {cs['config']['seed_start']}–{cs['config']['seed_start'] + cs['config']['num_episodes'] - 1} "
            f"| {c['successes']}/{c['episodes']} | {c['frames']} | {tr.get('steps', 'skip')} | {meta.get('device', '?')} "
            f"| {tr.get('episodes', '-')} eps / {tr.get('frames', '-')} fr | {vv('nominal')} | {vv('real_perturb')} "
            f"| {r['collect_time_s'] / 60:.1f} / {r['train_time_s'] / 60:.1f} / {r['eval_time_s'] / 60:.1f} | {r['disk_mb']:.0f} |")


if __name__ == "__main__":
    runs = sys.argv[1:] or ["seed0", "seed1"]
    print("| run | iter | beta | collect seeds | collect succ | collect frames | train steps | device | train data "
          "| val nominal (avg steps) | val real_perturb (avg steps) | collect/train/val min | run dir MB |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for run in runs:
        p = D / run / "dagger_log.json"
        if not p.exists():
            continue
        for r in sorted(json.load(open(p)), key=lambda r: r["iter"]):
            print(row(run, r))
