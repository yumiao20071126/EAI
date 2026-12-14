"""Physics sanity checks: joint tracking, cube resting stability, grasp slip during aggressive transport.

Run: MUJOCO_GL=egl python -m so101sim.tests.test_physics
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from so101sim import PerturbConfig, make_env, make_expert  # noqa: E402
from so101sim.env import HOME  # noqa: E402


def tracking():
    env = make_env("lift", render=False)
    mid = np.concatenate([HOME, [0.0, -0.6, 0.6, 0.9, 0.0, 0.3]])
    res = []
    for dq in (0.05, 0.1, 0.2):
        env.reset(seed=0)
        for _ in range(40):
            env.step(mid)
        a = env.q_true().copy()
        a[6:11] += dq
        errs = []
        for t in range(10):
            env.step(a)
            errs.append(np.abs(env.q_true()[6:11] - a[6:11]).max())
        res.append((dq, errs[0], errs[1], errs[4]))
    for dq, e1, e2, e5 in res:
        print(f"step {dq:.2f} rad on 5 arm joints: max err after 1 step {e1:.4f}, 2 steps {e2:.4f}, 5 steps {e5:.4f}")
    # steady-state hold error at home (gravity compensation)
    env.reset(seed=0)
    for _ in range(40):
        env.step(np.concatenate([HOME, HOME]))
    print("steady-state |q - target| at HOME (rad):", np.abs(env.q_true() - np.concatenate([HOME, HOME]))[[0, 1, 2, 3, 4, 6, 7, 8, 9, 10]].max().round(5))


def resting():
    env = make_env("stack", render=False)
    env.reset(seed=1)
    p0 = {c: env.cube_pose(c)[0] for c in ("red", "green")}
    a = np.concatenate([HOME, HOME])
    for _ in range(200):
        env.step(a)
    for c in ("red", "green"):
        print(f"{c} cube drift after 10 s at rest: {np.linalg.norm(env.cube_pose(c)[0] - p0[c]) * 1000:.3f} mm")


def grasp_slip(pert):
    """Grasp with the expert, then swing the arm around fast; measure cube motion relative to the grasp site."""
    env = make_env("lift", render=False, perturb=pert, max_steps=1000)
    ex = make_expert("lift")
    worst = []
    for seed in range(10):
        env.reset(seed=seed)
        ex.reset(env)
        for t in range(200):
            a = ex.act(env)
            if env.priv_state()["right_grasp_red"] and env.cube_bottom_z("red") > 0.03:
                break
            env.step(a)
        pr = env.priv_state()
        R = pr["right_ee_xmat"]
        rel0 = R.T @ (pr["red_pos"] - pr["right_ee_pos"])
        q = env.q_true()
        a = q + pr["joint_offset"]
        a[11] = -0.1 + pr["joint_offset"][11]
        maxv, maxrel = 0.0, 0.0
        for k in range(60):  # aggressive sinusoidal pan/lift/wrist swing (~1 rad/s peaks)
            tt = k * 0.05
            b = a.copy()
            b[6] += 0.5 * np.sin(2.0 * tt)
            b[7] += -0.25 * (1 - np.cos(2.0 * tt))
            b[9] += 0.3 * np.sin(3.0 * tt)
            b[10] += 0.8 * np.sin(2.5 * tt)
            env.step(b)
            pr = env.priv_state()
            R = pr["right_ee_xmat"]
            rel = R.T @ (pr["red_pos"] - pr["right_ee_pos"])
            maxrel = max(maxrel, np.linalg.norm(rel - rel0))
            maxv = max(maxv, np.linalg.norm(pr["red_linvel"]))
        held = env.priv_state()["right_grasp_red"]
        worst.append((seed, held, maxrel * 1000, maxv))
    for s, h, r, v in worst:
        print(f"  seed {s}: still held={h}  max slip rel. to gripper {r:.2f} mm  max cube speed {v:.2f} m/s")
    return all(w[1] for w in worst)


if __name__ == "__main__":
    tracking()
    resting()
    print("grasp slip, nominal:")
    ok1 = grasp_slip(PerturbConfig.none())
    print("grasp slip, real():")
    ok2 = grasp_slip(PerturbConfig.real())
    print("ALL HELD" if ok1 and ok2 else "SOME DROPPED")
