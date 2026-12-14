"""Print markdown tables of the exp_ablation runs: per-iteration in-loop val (50 seeds), final val (200 seeds), test (100).
usage: .venv/bin/python exp/exp_ablation/summarize.py"""
import json
from pathlib import Path

P = Path("/home/qhhu/yushi/proj")
D = P / "exp/exp_ablation"
JOBS = [("full_ref", "abl_full_ref"), ("no_dart", "abl_no_dart"), ("no_dr", "abl_no_dr"), ("no_wrist", "abl_no_wrist"),
        ("bc900", "abl_bc_equal_data")]
JOBS += [("rep2_" + j, m + "_rep2") for j, m in JOBS[:5]]  # optional lift training-seed replicates
JOBS += [("stack_" + j, m) for j, m in JOBS[:5]]            # stack ablations (same method strings, task=stack)
JOBS += [("rep2_stack_full_ref", "abl_full_ref_rep2"), ("rep2_stack_bc900", "abl_bc_equal_data_rep2")]  # stack replicates


def load(p):
    try:
        x = json.load(open(p))
        return x if isinstance(x, list) else [x]
    except Exception:
        return []


def fmt(r):
    if r is None:
        return "-"
    s = r.get("avg_steps_success")
    return f"{r['successes']}/{r['episodes']} ({s:.1f})" if s is not None else f"{r['successes']}/{r['episodes']} (-)"


print("## In-loop validation (seeds 50000-50049, 50 eps/condition): successes (avg steps on success)")
print("| job | iter | data eps / frames | train steps | train min | device | nominal | real_perturb |")
print("|---|---|---|---|---|---|---|---|")
for job, m in JOBS:
    log = load(D / job / "dagger_log.json")
    for r in log:
        tr = dict(r.get("train", {}))
        dev, tmin = "?", r.get("train_time_s", 0) / 60
        cdir = D / job / "ckpt" / f"iter{r['iter']}"
        if (cdir / "config.json").exists():
            meta = json.load(open(cdir / "config.json"))["meta"]
            dev = meta.get("device", "?")
            tr.setdefault("episodes", meta.get("episodes"))
            tr.setdefault("frames", meta.get("frames"))
        if tr.get("skipped") and (cdir / "log.json").exists():  # training done by an earlier (restarted) process
            lm = json.load(open(cdir / "log.json"))["meta"]
            tr["steps"], tmin = lm.get("total_steps", "?"), lm.get("train_time_s", 0) / 60
        v = r.get("val", {})
        mt = f"{m} ({'stack' if 'stack_' in job else 'lift'})"
        print(f"| {mt} | {r['iter']} | {tr.get('episodes', '?')} / {tr.get('frames', '?')} | {tr.get('steps', '?')} | "
              f"{tmin:.1f} | {dev} | {fmt(v.get('nominal'))} | {fmt(v.get('real_perturb'))} |")

for title, fn in [("Final checkpoint, VALIDATION seeds 50000-50199", "exp_ablation_val.json"),
                  ("Final checkpoint, TEST seeds 100000-100099", "exp_ablation_test.json")]:
    recs = load(P / "results" / fn) + load(P / "results" / fn.replace("exp_ablation_", "exp_ablation_rep2_"))
    print(f"\n## {title} ({fn})")
    conds = ["nominal", "real_perturb", "hard_perturb"]
    print("| method | " + " | ".join(conds) + " |")
    print("|---|" + "---|" * len(conds))
    for job, m in JOBS:
        task = "stack" if "stack_" in job else "lift"
        rows = [r for r in recs if r.get("method") == m and r.get("task") == task]
        if not rows:
            continue
        m = f"{m} ({task})"
        cells = []
        for c in conds:
            rc = [r for r in rows if r.get("condition") == c]
            cells.append(fmt(rc[-1]) + (f" [x{len(rc)} records!]" if len(rc) > 1 else "") if rc else "-")
        print(f"| {m} | " + " | ".join(cells) + " |")
