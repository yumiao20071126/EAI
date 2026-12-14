"""Speed benchmark: env steps/s (single process) with 3 cameras at 96x128 and 480x640, and without rendering."""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
os.environ.setdefault("MUJOCO_GL", "egl")
from so101sim import PerturbConfig, make_env, make_expert  # noqa: E402


def bench(size, render=True, pert=PerturbConfig.none(), n=300):
    env = make_env("stack", image_size=size, perturb=pert, render=render)
    ex = make_expert("stack")
    env.reset(seed=0)
    ex.reset(env)
    acts = []
    t = time.time()
    for k in range(n):
        a = ex.act(env)
        acts.append(a)
        _, _, term, trunc, _ = env.step(a)
        if term or trunc:
            env.reset(seed=k + 1)
    t_exp = time.time() - t
    env.reset(seed=0)
    t = time.time()
    for a in acts:
        env.step(a)
    t_env = time.time() - t
    t = time.time()
    for k in range(20):
        env.reset(seed=k)
    t_reset = (time.time() - t) / 20
    env.close()
    return n / t_env, n / t_exp, t_reset


if __name__ == "__main__":
    for size, render, pert, name in [((96, 128), True, PerturbConfig.none(), "96x128, 3 cams"),
                                     ((96, 128), True, PerturbConfig.real(), "96x128, 3 cams, real()"),
                                     (None, True, PerturbConfig.none(), "480x640, 3 cams"),
                                     ((96, 128), False, PerturbConfig.none(), "no rendering")]:
        s_env, s_exp, t_reset = bench(size, render, pert)
        print(f"{name:26s}: env.step {s_env:6.0f} steps/s | expert+env {s_exp:6.0f} steps/s | reset {t_reset * 1000:.1f} ms")
