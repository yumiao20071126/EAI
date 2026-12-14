"""Verify that make_expert(task) and make_expert(task, variant="v1") are bit-identical to the UNMODIFIED expert
(copy saved before any edit: exp/teacher_v2/expert_v1_orig.py, md5 in orig_md5.txt). Compares every action and the
full privileged state (q_true, cube poses) along whole episodes, render=False (physics identical to rendering).

  $PY exp/teacher_v2/scripts/verify_v1_identical.py --seeds 0 4 --conds nominal real_perturb hard_perturb
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, "/home/qhhu/yushi/proj")
ORIG = "/home/qhhu/yushi/proj/exp/teacher_v2/expert_v1_orig.py"


def _load_orig():
    import so101sim  # noqa: F401  (package for the relative imports)
    spec = importlib.util.spec_from_file_location("so101sim._expert_v1_orig", ORIG)
    mod = importlib.util.module_from_spec(spec)
    mod.__package__ = "so101sim"
    spec.loader.exec_module(mod)
    return mod


def _episode(env, ex, seed):
    env.reset(seed=seed)
    ex.reset(env)
    acts, qs, cubes = [], [], []
    info = {"success": False}
    for _ in range(env.max_steps):
        a = ex.act(env)
        p = env.unwrapped.priv_state()
        acts.append(np.asarray(a).copy())
        qs.append(np.asarray(p["q_true"]).copy())
        cubes.append(np.r_[p["red_pos"], p["red_quat"], p["green_pos"], p["green_quat"]])
        _, _, term, trunc, info = env.step(a)
        if term or trunc:
            break
    return np.array(acts), np.array(qs), np.array(cubes), bool(info["success"])


def _run(job):
    task, cond, seed = job
    from so101sim import PerturbConfig, make_env, make_expert
    pert = {"nominal": PerturbConfig.none(), "real_perturb": PerturbConfig.real(),
            "hard_perturb": PerturbConfig.hard()}[cond]
    orig = _load_orig()
    env = make_env(task, render=False, perturb=pert)
    ref = _episode(env, orig.make_expert(task), seed)
    out = []
    for name, ex in (("default", make_expert(task)), ("v1", make_expert(task, variant="v1"))):
        r = _episode(env, ex, seed)
        same = all(x.shape == y.shape and np.array_equal(x, y) for x, y in zip(ref[:3], r[:3])) and ref[3] == r[3]
        out.append((name, same))
    return task, cond, seed, len(ref[0]), ref[3], out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs=2, default=[0, 4])
    ap.add_argument("--conds", nargs="+", default=["nominal", "real_perturb", "hard_perturb"])
    ap.add_argument("--procs", type=int, default=2)
    a = ap.parse_args()
    jobs = [(t, c, s) for t in ("lift", "stack", "sort") for c in a.conds for s in range(*a.seeds)]
    with Pool(a.procs) as pool:
        res = pool.map(_run, jobs)
    n_ok = 0
    for task, cond, seed, T, succ, out in res:
        ok = all(s for _, s in out)
        n_ok += ok
        print(f"{task:5s} {cond:13s} seed {seed}: steps {T} success {succ} identical {out}")
    print(f"IDENTICAL episodes: {n_ok}/{len(res)} (default and variant='v1' vs unmodified expert)")


if __name__ == "__main__":
    main()
