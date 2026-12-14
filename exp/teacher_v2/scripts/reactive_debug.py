"""Find which seeds fail the test_reactive recovery check for a variant and print the phase histogram of the end."""
import sys
from collections import Counter
import numpy as np
sys.path.insert(0, "/home/qhhu/yushi/proj")
from so101sim import PerturbConfig, make_env, make_expert  # noqa: E402

variant, task, cond = sys.argv[1], sys.argv[2], sys.argv[3]
pert = PerturbConfig.none() if cond == "nominal" else PerturbConfig.real()
env = make_env(task, render=False, perturb=pert)
ex = make_expert(task) if variant == "v1" else make_expert(task, variant=variant)
for seed in range(20):
    rng = np.random.default_rng(seed)
    env.reset(seed=seed)
    ex.reset(env)
    k_bad = rng.integers(20, 60)
    info = {"success": False}
    ph = []
    for t in range(env.max_steps):
        a = ex.act(env)
        ph.append((ex.phase.get("left"), ex.phase.get("right")))
        if t < k_bad:
            a = a + rng.normal(0, 0.15, 12).astype(np.float32)
            if rng.random() < 0.1:
                a[11] = rng.uniform(-0.1, 1.0)
        _, _, term, trunc, info = env.step(a)
        if term or trunc:
            break
    if not info["success"]:
        p = env.unwrapped.priv_state()
        print(variant, task, cond, "seed", seed, "FAILED steps", t + 1, "last-200 phases", Counter(ph[-200:]).most_common(6),
              "red", np.round(p["red_pos"], 3), "green", np.round(p["green_pos"], 3))
print("done", variant, task, cond)
