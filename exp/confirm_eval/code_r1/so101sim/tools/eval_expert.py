"""Evaluate the privileged expert.

    python -m so101sim.tools.eval_expert --seeds 0 50 --out /tmp/x.json          # dev seeds
    python -m so101sim.tools.eval_expert --seeds 100000 100100 --out proj/results/expert_privileged.json

Rendering is disabled (physics/expert do not depend on images), max 8 worker processes.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
os.environ.setdefault("MUJOCO_GL", "egl")


def _run(args):
    task, cond, seeds = args
    from so101sim import PerturbConfig, make_env, make_expert
    pert = {"nominal": PerturbConfig.none(), "real_perturb": PerturbConfig.real(),
            "hard_perturb": PerturbConfig.hard()}[cond]
    env = make_env(task, render=False, perturb=pert)
    ex = make_expert(task)
    out = []
    for seed in seeds:
        env.reset(seed=seed)
        ex.reset(env)
        info = {"success": False}
        t = 0
        for t in range(env.max_steps):
            _, _, term, trunc, info = env.step(ex.act(env))
            if term or trunc:
                break
        out.append((seed, bool(info["success"]), t + 1))
    return task, cond, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs=2, default=[0, 50])
    ap.add_argument("--tasks", nargs="+", default=["lift", "stack", "sort"])
    ap.add_argument("--conds", nargs="+", default=["nominal", "real_perturb"])
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--append", action="store_true", help="append records to an existing --out file (keeps old ones)")
    a = ap.parse_args()
    seeds = list(range(a.seeds[0], a.seeds[1]))
    chunks = [seeds[i::4] for i in range(4)]
    jobs = [(t, c, ch) for t in a.tasks for c in a.conds for ch in chunks]
    t0 = time.time()
    with Pool(min(a.procs, 8)) as pool:
        res = pool.map(_run, jobs)
    agg = {}
    for task, cond, out in res:
        agg.setdefault((task, cond), []).extend(out)
    records = []
    for (task, cond), out in sorted(agg.items()):
        out.sort()
        succ = [o for o in out if o[1]]
        rec = {"method": "privileged_expert", "task": task, "condition": cond,
               "seeds": [a.seeds[0], a.seeds[1] - 1], "episodes": len(out), "successes": len(succ),
               "success_rate": len(succ) / len(out),
               "avg_steps_success": (sum(o[2] for o in succ) / len(succ)) if succ else None,
               "train_info": {}, "failed_seeds": [o[0] for o in out if not o[1]],
               "notes": "so101sim scripted reactive expert using privileged state (true cube poses, contacts, true "
                        "joint angles + calibration offset); no images."}
        records.append(rec)
        print(f"{task:6s} {cond:13s} {len(succ)}/{len(out)}  avg_steps_success={rec['avg_steps_success']}  "
              f"failed={rec['failed_seeds'][:10]}")
    print(f"total time {time.time() - t0:.1f}s")
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        if a.append and os.path.exists(a.out):
            with open(a.out) as f:
                old = json.load(f)
            old = old if isinstance(old, list) else [old]
            records = old + records
        tmp = a.out + ".tmp"
        with open(tmp, "w") as f:
            json.dump(records, f, indent=1)
        os.replace(tmp, a.out)


if __name__ == "__main__":
    main()
