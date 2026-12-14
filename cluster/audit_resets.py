"""Verify the calibrated collection plan, without GL, before spending GPU time."""
from collections import Counter
from contextlib import ExitStack
import argparse
import json
from pathlib import Path

import numpy as np

from cluster.calibrated import CalibratedEnv
from cluster.dynamics import RandomizedEnv
from learn.common import TASKS, write_json
from learn.joint_space import bounded_chunk
from so101sim import PerturbConfig


def audit_task(task, path):
    n = 400 if task == "sort" else 300
    first = 32000 + TASKS.index(task) * 4000
    sources, layouts, delays = Counter(), Counter(), Counter()
    recorded, poses, original, materials = set(), [], [], []
    resamples = adjusted = projected = total = 0
    with ExitStack() as pool:
        models = {}
        for i, perturb in enumerate((PerturbConfig.none(), PerturbConfig.real())):
            args = dict(task=task, perturb=perturb, render=False)
            models[i] = CalibratedEnv(reset_bank=path, **args), RandomizedEnv(**args)
            for env in models[i]:
                pool.callback(env.close)
        for offset, count in [(0, n), (600, 150), (1200, 150)]:
            for seed in range(first + offset, first + offset + count):
                e, old = models[seed % 2]
                obs, info = e.reset(seed=seed)
                q = e.q_measured()
                bounded_chunk(q[None], q, task != "sort")
                box = "middle" if task == "sort" else "right"
                if (not e.observation_space.contains(obs) or info["arm_contact_ever"]
                        or any(not e._inside_target(c, e.cube_pose(c)[0], box) for c in e.active_cubes)):
                    raise ValueError(f"Invalid {task} reset at {seed}")
                meta = e.episode_metadata()
                total += 1
                adjusted += int(any(meta.get(s + "_clearance_adjustment_deg", 0) for s in e.qadr))
                resamples += int(e.reset_resamples > 0)
                projected += int(meta["projection_deg"] > 0)
                if offset:
                    continue
                old.reset(seed=seed)
                original.append(old.q_measured())
                poses.append(q)
                sources[e.source] += 1
                layouts[e.layout_mode] += 1
                delays[e.perturb.obs_latency_steps] += 1
                materials.append([meta["red_kg"]*1000, meta["right_pad_mu"]])
                if e.source == "recorded":
                    recorded.add(meta["episode"])
        real = [r["q"] for r in e.records]
        if len(recorded) != len(real):
            raise ValueError(f"Not every training pose was sampled for {task}")
        elbow = {name: round(float(np.rad2deg(np.median(np.asarray(values)[:, 8]))), 2)
                 for name, values in (("training_recordings", real), ("previous", original), ("new", poses))}
    return dict(resets_checked=total, clearance_adjusted=adjusted, pose_projected=projected,
                layout_resampled=resamples, first_stage=dict(samples=n, sources=dict(sources),
                unique_recordings=len(recorded), layouts=dict(layouts), delay_steps=dict(delays),
                right_elbow_median_deg=elbow, red_mass_g_and_right_pad_mu_range=
                np.round([np.min(materials, axis=0), np.max(materials, axis=0)], 5).tolist()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profiles", type=Path)
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = {task: audit_task(task, args.profiles / f"{task}.json") for task in args.tasks}
    if args.output:
        write_json(args.output, report)
    print(json.dumps(report, indent=2))
