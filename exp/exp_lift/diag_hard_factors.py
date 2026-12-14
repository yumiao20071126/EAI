"""Post-hoc diagnosis (frozen bc_dagger, VALIDATION seeds only, never used for selection): which component of
PerturbConfig.hard() breaks the student? Runs the learn.evaluate episode loop (get_action -> execute all returned
actions) under custom perturbation configs.
usage: python exp/exp_lift/diag_hard_factors.py CKPT OUT_JSON [N_EPISODES] [WORKERS]
"""
import dataclasses
import json
import multiprocessing as mp
import os
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, "/home/qhhu/yushi/proj")
import numpy as np


def configs():
    from so101sim import PerturbConfig as P
    H, R = P.hard(), P.real()
    return {
        "hard": H,
        "hard_no_deadband": dataclasses.replace(H, servo_deadband_deg=0.0),
        "hard_no_latency": dataclasses.replace(H, obs_latency_steps=0),
        "hard_no_deadband_no_latency": dataclasses.replace(H, servo_deadband_deg=0.0, obs_latency_steps=0),
        "real_plus_deadband": dataclasses.replace(R, servo_deadband_deg=0.5),
        "real_plus_latency": dataclasses.replace(R, obs_latency_steps=1),
        "real_plus_wristcam": dataclasses.replace(R, wrist_cam_trans=0.004, wrist_cam_rot_deg=3.0),
    }


_W = {}


def _run(job):
    from learn.common import setup_env_vars, make_env_retry, get_sim
    if "init" not in _W:
        setup_env_vars(1)
        _W["init"] = True
    from learn.policy import LearnedPolicy
    ck, cfg_name, n_exec, seed = job
    key = (cfg_name,)
    if key not in _W:
        sim = get_sim("so101sim")
        _W[key] = make_env_retry(sim, task="lift", image_size=(96, 128), cameras=("front", "right_wrist"),
                                 perturb=configs()[cfg_name], max_steps=None)
    pk = ("pol", n_exec)
    if pk not in _W:
        _W[pk] = LearnedPolicy(ck, n_exec=n_exec, num_threads=1)
    env, pol = _W[key], _W[pk]
    obs, info = env.reset(seed=seed)
    pol.reset()
    steps, success, done = 0, False, False
    while not done:
        for a in np.asarray(pol.get_action(obs), np.float32).reshape(-1, 12):
            obs, _, term, trunc, info = env.step(a)
            steps += 1
            success = success or bool(info.get("success", False))
            done = bool(term or trunc)
            if done:
                break
    return cfg_name, n_exec, seed, success, steps


if __name__ == "__main__":
    ck, out = sys.argv[1], sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 50
    nw = int(sys.argv[4]) if len(sys.argv) > 4 else 6
    plan = [(c, 1) for c in configs()] + [("real_plus_deadband", 2), ("hard_no_latency", 2)]
    jobs = [(ck, c, ne, s) for c, ne in plan for s in range(50000, 50000 + n)]
    assert all(50000 <= j[3] < 50200 for j in jobs)
    res = {}
    with mp.get_context("spawn").Pool(nw) as pool:
        for c, ne, s, succ, st in pool.imap_unordered(_run, jobs, chunksize=4):
            res.setdefault(f"{c}|n_exec={ne}", []).append({"seed": s, "success": succ, "steps": st})
    summary = {}
    for k, v in sorted(res.items()):
        v.sort(key=lambda e: e["seed"])
        ok = [e for e in v if e["success"]]
        summary[k] = {"successes": len(ok), "episodes": len(v),
                      "avg_steps_success": float(np.mean([e["steps"] for e in ok])) if ok else None,
                      "failed": [e["seed"] for e in v if not e["success"]]}
        print(f"{k:40s} {len(ok):3d}/{len(v)}  avg_steps={summary[k]['avg_steps_success']}", flush=True)
    json.dump({"ckpt": ck, "seeds": [50000, 50000 + n - 1], "summary": summary, "per_episode": res,
               "note": "post-hoc diagnosis on validation seeds; frozen model; not used for any selection"},
              open(out, "w"), indent=1)
