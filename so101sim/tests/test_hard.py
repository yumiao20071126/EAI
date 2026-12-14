"""Checks for the PerturbConfig.hard() stress-test terms.

Run: MUJOCO_GL=egl python -m so101sim.tests.test_hard
"""
import dataclasses
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from so101sim import PerturbConfig, make_env, make_expert  # noqa: E402


def rollout(pert, seed=100000, n=40, task="stack"):
    env = make_env(task, image_size=(96, 128), perturb=pert)
    ex = make_expert(task)
    obs, info = env.reset(seed=seed)
    ex.reset(env)
    obs_l, q_l, acts = [obs], [env.q_true()], []
    for _ in range(n):
        a = ex.act(env)
        acts.append(a)
        obs, *_ = env.step(a)
        obs_l.append(obs)
        q_l.append(env.q_true())
    env.close()
    return obs_l, q_l, acts, info


def latency():
    hard = PerturbConfig.hard()
    o1, q1, a1, _ = rollout(hard)
    o0, q0, a0, _ = rollout(dataclasses.replace(hard, obs_latency_steps=0))
    same_phys = all(np.array_equal(x, y) for x, y in zip(q1, q0))
    shifted = all(np.array_equal(o1[t]["state"]["right_arm"], o0[max(t - 1, 0)]["state"]["right_arm"]) and
                  all(np.array_equal(o1[t]["images"][c], o0[max(t - 1, 0)]["images"][c]) for c in o0[0]["images"])
                  for t in range(len(o1)))
    print(f"latency: physics identical with/without latency (privileged expert): {same_phys}; "
          f"obs[t] == undelayed obs[t-1] (state+images, obs[0] repeated at reset): {shifted}")


def init_and_draws():
    """Cube layout and the shared real()-term draws are identical across none / real / hard."""
    envs = {k: make_env("sort", render=False, perturb=getattr(PerturbConfig, k)()) for k in ("none", "real", "hard")}
    ok_layout, ok_ratio = True, True
    for seed in range(100000, 100020):
        for e in envs.values():
            e.reset(seed=seed)
        p = {k: (e.cube_pose("red")[0][:2], e.cube_pose("green")[0][:2]) for k, e in envs.items()}
        # sampled layout is identical; the 10 settle substeps in reset() move cubes of different size by < 0.1 mm
        ok_layout &= all(np.allclose(p["none"][i], p[k][i], atol=1e-4) for k in ("real", "hard") for i in range(2))
        # joint offsets: same unit draw, scaled 2deg vs 4deg
        ok_ratio &= np.allclose(envs["hard"].joint_offset, 2.0 * envs["real"].joint_offset)
    print(f"cube layout identical none/real/hard: {ok_layout}; hard joint offsets == 2x real offsets (same draws): {ok_ratio}")


def deadband():
    pert = PerturbConfig(servo_deadband_deg=0.5)
    env = make_env("lift", render=False, perturb=pert)
    env.reset(seed=0)
    q = env.q_true()
    a = q.copy()
    for _ in range(10):
        env.step(a)
    q_hold = env.q_true()
    small = q_hold.copy()
    small[6:11] += np.radians(0.3)       # inside the deadband -> no reaction
    for _ in range(10):
        env.step(small)
    d_small = np.degrees(np.abs(env.q_true()[6:11] - q_hold[6:11])).max()
    big = q_hold.copy()
    big[6:11] += np.radians(2.0)         # outside -> tracks
    for _ in range(10):
        env.step(big)
    err_big = np.degrees(np.abs(env.q_true()[6:11] - big[6:11])).max()
    print(f"deadband 0.5deg: 0.3deg command change moved joints by {d_small:.3f} deg (expect ~0); "
          f"2deg command tracked to {err_big:.3f} deg (expect < 0.5)")


def wrist_mount():
    hard = PerturbConfig.hard()
    o1, _, _, _ = rollout(hard, n=5)
    o0, _, _, _ = rollout(dataclasses.replace(hard, wrist_cam_trans=0.0, wrist_cam_rot_deg=0.0), n=5)
    print("wrist mount error changes wrist images:", not np.array_equal(o1[-1]["images"]["right_wrist"], o0[-1]["images"]["right_wrist"]),
          "| front image unchanged by it:", np.array_equal(o1[-1]["images"]["front"], o0[-1]["images"]["front"]))


if __name__ == "__main__":
    init_and_draws()
    latency()
    deadband()
    wrist_mount()
