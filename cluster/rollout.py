"""Restartable, single-renderer evaluation. The policy only sees the public observation."""
from __future__ import annotations

import argparse
import faulthandler
import json
import os
from pathlib import Path
import time

import numpy as np

from learn.common import DEFAULT_CAMERAS, make_perturb, write_json
from learn.provenance import code_id, digest, guard
import so101sim

CONDITIONS = ("nominal", "real_perturb", "hard_perturb")


def run_episode(env, policy, seed, clearance=None):
    obs, _ = env.reset(seed=seed)
    policy.reset()
    task = env.task
    sides = (("right", "red"), ("left", "green")) if task == "sort" else (("right", "red"),)
    flags = {color: {"touch": False, "grasp": False, "lift": False, "height_mm": 0.}
             for _, color in sides}
    counts = np.zeros(12, dtype=int)
    clipped = steps = 0
    closest = 0.15
    start = time.monotonic()
    while steps < env.max_steps:
        chunk = np.asarray(policy.get_action(obs), dtype=np.float32)
        if chunk.ndim != 2 or chunk.shape[1] != 12 or len(chunk) < 1 or not np.isfinite(chunk).all():
            raise ValueError("Expected finite [horizon,12] targets")
        for target in chunk:
            # Instrumentation only. Never pass the calibration offsets, cube poses
            # or contact flags back to the policy.
            raw = target - env.joint_offset
            hit = (raw > env.jhi + 1e-4) | (raw < env.jlo - 1e-4)
            counts += hit
            clipped += int(hit.any())
            obs, _, success, timeout, info = env.step(target)
            steps += 1
            for arm, color in sides:
                p = info["priv"]
                f = flags[color]
                f["touch"] |= bool(p[f"{arm}_touch_{color}"])
                f["grasp"] |= bool(p[f"{arm}_grasp_{color}"])
                f["height_mm"] = max(f["height_mm"], float(p[f"{color}_bottom_z"]) * 1000)
                f["lift"] |= f["height_mm"] >= 50.
            if clearance is not None:
                closest = min(closest, clearance(env.data.qpos)[0])
            if success or timeout:
                return dict(seed=seed, steps=steps, success=bool(success), timeout=bool(timeout),
                            clipped_steps=clipped, joint_clips=counts.tolist(), objects=flags,
                            arm_contact=bool(info["arm_contact_ever"]),
                            min_hull_mm=round(closest * 1000, 2) if clearance else None,
                            policy_stats=getattr(policy, "diagnostics", {}),
                            seconds=round(time.monotonic() - start, 3))
    raise RuntimeError("Environment did not terminate at max_steps")


def evaluate(task, ckpt, dest, condition, seeds, method, device="cuda:0", mode="raw", watchdog=180):
    from exp.confirm_eval.tools.armprox import ArmClearance
    seeds = list(seeds)
    if not seeds or seeds != list(range(seeds[0], seeds[-1] + 1)):
        raise ValueError("Use a nonempty consecutive seed range")
    n_exec = 1 if mode == "hybrid" else 2
    key = dict(task=task, condition=condition, mode=mode, method=method,
               sha256=digest(ckpt), code=code_id(), seeds=[seeds[0], seeds[-1]], n_exec=n_exec,
               arm_contacts=task == "sort", device=device)
    dest = Path(dest)
    folder = dest / "episodes" / condition
    guard(folder, key)
    rows = []
    env = None
    def arm_watchdog():
        if watchdog:
            faulthandler.dump_traceback_later(watchdog, exit=True)
    try:
        for seed in seeds:
            path = folder / f"{seed}.json"
            if path.is_file():
                row = json.loads(path.read_text())
                if row["seed"] != seed or row["steps"] <= 0:
                    raise ValueError(f"Invalid cached episode {path}")
            else:
                arm_watchdog()
                if env is None:
                    print("Opening renderer", task, condition, flush=True)
                    # Create GL before touching CUDA. Never launch concurrent EGL workers.
                    env = so101sim.make_env(task, image_size=None, cameras=DEFAULT_CAMERAS[task],
                                             perturb=make_perturb(so101sim, condition))
                    prox = ArmClearance(env.model) if task == "sort" else None
                    print("Loading policy", mode, device, flush=True)
                    from learn.policy import LearnedPolicy
                    policy = LearnedPolicy(str(ckpt), task=task, device=device, num_threads=1, n_exec=n_exec)
                    if policy.meta.get("task") not in (task, None) or policy.cameras != DEFAULT_CAMERAS[task]:
                        raise ValueError("Checkpoint task or cameras do not match this rollout")
                    if mode == "hybrid":
                        from sim2real.guided import GuidedPolicy
                        policy = GuidedPolicy(task, policy)
                    elif mode != "raw":
                        raise ValueError(mode)
                row = run_episode(env, policy, seed, prox)
                write_json(path, row)
                print(task, method, mode, condition, seed, row["success"], row["steps"],
                      "clipped", row["clipped_steps"], row["objects"], flush=True)
                faulthandler.cancel_dump_traceback_later()
            rows.append(row)
    finally:
        if env is not None:
            arm_watchdog()
            env.close()
        faulthandler.cancel_dump_traceback_later()
    n = len(rows)
    k = sum(r["success"] for r in rows)
    summary = dict(**key, episodes=n, successes=k, success_rate=k / n,
                   clipped_fraction=sum(r["clipped_steps"] for r in rows) / sum(r["steps"] for r in rows),
                   contact_episodes=sum(r["arm_contact"] for r in rows),
                   successes_without_arm_contact=sum(r["success"] and not r["arm_contact"] for r in rows),
                   per_episode=rows)
    write_json(dest / (condition + ".json"), summary)
    print(f"{method} {task} {condition} {mode} {k}/{n}", flush=True)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=tuple(DEFAULT_CAMERAS))
    p.add_argument("ckpt", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--method", required=True)
    p.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=list(CONDITIONS))
    p.add_argument("--start", type=int, default=101000)
    p.add_argument("--count", type=int, default=50)
    p.add_argument("--mode", choices=("raw", "hybrid"), default="raw")
    p.add_argument("--cpu", action="store_true", help="Explicit local diagnostics only")
    args = p.parse_args()
    if not args.cpu and "SLURM_JOB_ID" not in os.environ:
        p.error("GPU evaluation requires a GPU allocation")
    for cond in args.conditions:
        evaluate(args.task, args.ckpt, args.out, cond, range(args.start, args.start + args.count),
                 args.method, device="cpu" if args.cpu else "cuda:0", mode=args.mode)
