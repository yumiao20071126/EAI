"""(1) determinism of reset/step/images for a seed; (2) expert recovery from states visited by another policy.

Run: MUJOCO_GL=egl python -m so101sim.tests.test_reactive
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from so101sim import PerturbConfig, make_env, make_expert  # noqa: E402


def determinism():
    outs = []
    for _ in range(2):
        env = make_env("stack", image_size=(96, 128), perturb=PerturbConfig.real())
        ex = make_expert("stack")
        obs, _ = env.reset(seed=1234)
        ex.reset(env)
        acc = [obs["images"]["front"].astype(np.int64).sum(), obs["state"]["right_arm"].sum()]
        for _ in range(30):
            obs, *_ = env.step(ex.act(env))
        acc += [obs["images"]["right_wrist"].astype(np.int64).sum(), obs["state"]["right_arm"].sum()]
        outs.append(acc)
        env.close()
    print("determinism:", "OK" if np.allclose(outs[0], outs[1]) else f"MISMATCH {outs}")


def recovery(task, n=20, noise_steps=(20, 60), pert=PerturbConfig.none()):
    """Mix: a 'bad policy' (expert + large noise, or random holds) for some steps, then the expert alone."""
    env = make_env(task, render=False, perturb=pert)
    ex = make_expert(task)
    succ = 0
    for seed in range(n):
        rng = np.random.default_rng(seed)
        env.reset(seed=seed)
        ex.reset(env)
        k_bad = rng.integers(*noise_steps)
        info = {"success": False}
        for t in range(env.max_steps):
            a = ex.act(env)
            if t < k_bad:
                a = a + rng.normal(0, 0.15, 12).astype(np.float32)  # noisy learner
                if rng.random() < 0.1:
                    a[11] = rng.uniform(-0.1, 1.0)               # random gripper toggles (drops cubes)
            _, _, term, trunc, info = env.step(a)
            if term or trunc:
                break
        succ += info["success"]
    print(f"recovery {task:5s} ({'real' if not pert.is_none else 'nominal'}): {succ}/{n} succeed after noisy prefix")


if __name__ == "__main__":
    determinism()
    for task in ("lift", "stack", "sort"):
        recovery(task)
        recovery(task, pert=PerturbConfig.real())
