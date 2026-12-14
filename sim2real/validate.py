"""Closed-loop MuJoCo test through the teacher's actual PolicyFileAdapter, no robot I/O."""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys
import time

import numpy as np
from baseline.policy import SL

from .adapter import MAX_STEP, RATE
from .calibration import load_profile
from so101sim import PerturbConfig, make_env
from exp.confirm_eval.tools.armprox import ArmClearance

ROOT = Path(__file__).resolve().parents[1]


def run(task, spec, adapter, seed, condition, budget, capture=None):
    import mujoco

    profile = load_profile()
    sides = ("left", "right") if task == "sort" else ("right",)
    cams = ("front",) + tuple(s + "_wrist" for s in sides)
    env = make_env(task, image_size=None, cameras=cams, max_steps=RATE * budget,
                   perturb=getattr(PerturbConfig, condition)())
    try:
        if hasattr(adapter, "set_normalized_scales"):
            from console_simulation import SIMULATED_SPANS
            from robot_console import normalized_scale
            scales = {s + "_arm": normalized_scale(SIMULATED_SPANS[s + "_arm"]) for s in sides}
            adapter.reset(task, normalized=True)
            # The harness knows both simulated calibrations, including Lift.
            adapter.set_normalized_scales(scales)
        else:
            scales = {s + "_arm": np.ones(6) for s in sides}
            adapter.reset(task)
        env.reset(seed=seed)
        for side in sides:
            q = profile.arms[side].to_ik(spec.homes[side + "_arm"])
            env.data.qpos[env.qadr[side]] = q - env.joint_offset[SL[side]]
        env.data.qvel[:] = 0
        mujoco.mj_forward(env.model, env.data)
        obs = env._obs()
        clearance = ArmClearance(env.model) if task == "sort" else None
        min_dist = clearance(env.data.qpos)[0] if clearance else None
        last = None
        milliseconds = []
        for frame in range(RATE * budget):
            images = obs["images"].copy()
            # Model the inverted UVC mounts seen in the demo recordings. This is
            # a fixed property of the simulated rig, independent of policy flags.
            for side in sides:
                key = side + "_wrist"
                images[key] = images[key][::-1, ::-1].copy()
            if task != "sort":
                images["wrist"] = images.pop("right_wrist")
            state = {s + "_arm": (profile.arms[s].to_console(obs["state"][s + "_arm"]) /
                                   scales[s + "_arm"]).astype(np.float32)
                     for s in sides}
            raw = []
            begin = time.perf_counter()
            command = adapter.get_action({"state": state, "images": images, "task": {"prompt": spec.prompt}},
                                         strict=True, on_raw=lambda a: raw.append(a.copy()))
            milliseconds.append(1000 * (time.perf_counter() - begin))
            if not np.array_equal(command, raw[0]):
                raise AssertionError("Console clipped output")
            units = np.stack(list(scales.values()))
            command = command.reshape(len(sides), 6) * units
            delta = np.abs(command - last) if last is not None else np.abs(command - np.stack(list(state.values())) * units)
            if np.any(delta > MAX_STEP + 1e-4):
                raise AssertionError("Step bound violated")
            if len(sides) == 2 and np.all(np.max(delta, axis=1) > 1e-4):
                raise AssertionError("Both arms commanded to move at once")
            last = command.copy()
            target = np.r_[obs["state"]["left_arm"], obs["state"]["right_arm"]]
            for side, q in zip(sides, command):
                target[SL[side]] = profile.arms[side].to_ik(q)
            # 500 Hz physics, alternating 16/17 substeps to average exactly 30 Hz.
            env.n_substeps = round((frame + 1) / (RATE * env.model.opt.timestep)) - round(frame / (RATE * env.model.opt.timestep))
            obs, _, success, timeout, _ = env.step(target)
            if clearance:
                min_dist = min(min_dist, clearance(env.data.qpos)[0])
            if capture is not None:
                capture(env, obs, frame + 1, success, timeout)
            if success or timeout:
                break
        control = adapter.policy.controller
        return dict(task=task, condition=condition, seed=seed, frames=frame + 1,
                    seconds=round((frame + 1) / RATE, 2), success=bool(success),
                    min_hull_mm=None if min_dist is None else round(min_dist * 1000, 1),
                    policy_ms_p95=round(float(np.percentile(milliseconds, 95)), 2),
                    policy_ms_max=round(max(milliseconds), 2), attempts=control.diag["attempts"],
                    board=control.diag.get("board"), last_event=control.events[-1:] or None)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--console", type=Path, required=True, help="Extracted track1_robot_console folder")
    parser.add_argument("--tasks", nargs="+", default=["lift", "stack", "sort"], choices=["lift", "stack", "sort"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[37])
    parser.add_argument("--condition", choices=["none", "real"], default="none")
    parser.add_argument("--seconds", type=int, default=45, choices=range(1, 46), metavar="N")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    if args.verbose:
        logging.basicConfig(level=logging.INFO)
    sys.path.insert(0, str(args.console.resolve() / "scripts"))
    from robot_console import TASKS, PolicyFileAdapter
    adapter = PolicyFileAdapter(ROOT / "dummy_eval.py")
    ok = True
    for seed in args.seeds:
        for task in args.tasks:
            result = run(task, TASKS[task], adapter, seed, args.condition, args.seconds)
            print(json.dumps(result), flush=True)
            ok &= result["success"] and (result["min_hull_mm"] is None or result["min_hull_mm"] >= 10)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
