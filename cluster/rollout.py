"""Restartable, single-renderer evaluation. The policy only sees the public observation."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import faulthandler
import json
import multiprocessing as mp
import os
from pathlib import Path
import time

import numpy as np

from learn.common import DEFAULT_CAMERAS, make_perturb, write_json
from learn.provenance import code_id, digest, guard
import so101sim

CONDITIONS = ("nominal", "real_perturb", "hard_perturb")


def _load_policy(ckpt, task, device, mode, n_exec):
    """Initializer of the single inference worker. It never opens a GL context."""
    global _student
    from learn.policy import LearnedPolicy
    _student = LearnedPolicy(str(ckpt), task=task, device=device, num_threads=1, n_exec=n_exec)
    if _student.meta.get("task") not in (task, None) or _student.cameras != DEFAULT_CAMERAS[task]:
        raise ValueError("Checkpoint task or cameras do not match this rollout")
    if mode == "hybrid":
        from sim2real.guided import GuidedPolicy
        _student = GuidedPolicy(task, _student)
    elif mode != "raw":
        raise ValueError(mode)


def _infer(obs):
    if obs is None:
        _student.reset()
        return None, {}
    return _student.get_action(obs), _student.diagnostics


class IsolatedPolicy:
    """Keep EGL readback and policy inference in distinct processes."""
    def __init__(self, ckpt, task, device, mode, n_exec):
        # Forking a process with an active renderer can inherit invalid GL state.
        self.pool = ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn"),
                                        initializer=_load_policy, initargs=(ckpt, task, device, mode, n_exec))

    def reset(self):
        _, self.diagnostics = self.pool.submit(_infer, None).result()

    def get_action(self, obs):
        action, self.diagnostics = self.pool.submit(_infer, obs).result()
        return action

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)


def run_episode(env, policy, seed, clearance=None, on_progress=None):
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
    last_report = start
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
            if on_progress and time.monotonic() - last_report >= 5:
                on_progress(seed, steps)
                last_report = time.monotonic()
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
    env = policy = None

    def arm_watchdog(seed=None, steps=0):
        # Limit time without progress, not total duration of a long Sort episode.
        if seed is not None:
            print(f"Progress {task}/{condition} seed={seed} steps={steps}", flush=True)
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
                    # The parent is the only renderer. Only public observations
                    # go to the worker, never the environment or evaluation info.
                    env = so101sim.make_env(task, image_size=None, cameras=DEFAULT_CAMERAS[task],
                                             perturb=make_perturb(so101sim, condition))
                    prox = ArmClearance(env.model) if task == "sort" else None
                    print("Loading policy", mode, device, flush=True)
                    policy = IsolatedPolicy(ckpt, task, device, mode, n_exec)
                row = run_episode(env, policy, seed, prox, on_progress=arm_watchdog)
                write_json(path, row)
                print(task, method, mode, condition, seed, row["success"], row["steps"],
                      "clipped", row["clipped_steps"], row["objects"], flush=True)
                faulthandler.cancel_dump_traceback_later()
            rows.append(row)
    finally:
        arm_watchdog()
        try:
            if policy is not None:
                policy.close()
            if env is not None:
                env.close()
        finally:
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
    p.add_argument("--cpu-policy", "--cpu", dest="cpu", action="store_true",
                   help="Run the small policy on CPU. This does not change the rendering device.")
    args = p.parse_args()
    if not args.cpu and "SLURM_JOB_ID" not in os.environ:
        p.error("GPU evaluation requires a GPU allocation")
    for cond in args.conditions:
        evaluate(args.task, args.ckpt, args.out, cond, range(args.start, args.start + args.count),
                 args.method, device="cpu" if args.cpu else "cuda:0", mode=args.mode)
