"""Small deterministic physics checks without a renderer or a GPU."""
import numpy as np
import pytest
import mujoco

from so101sim import make_env, PerturbConfig, HOME, layout
from sim2real.calibration import load_profile


@pytest.mark.parametrize("enabled", [True, False])
def test_cross_arm_contacts_are_physical_and_reset(enabled):
    env = make_env("sort", render=False, arm_contacts=enabled)
    try:
        env.reset(seed=37)
        assert not env._arms_touch()
        # Both tools in the middle box, deliberately overlapping.
        pose = [0.73443, 0.28082, -0.51552, 1.65706, -0.78702, 0.6,
                -0.84502, 0.27814, -0.51149, 1.65706, -0.75713, 0.6]
        for i, side in enumerate(("left", "right")):
            env.data.qpos[env.qadr[side]] = pose[6*i:6*i+6]
        mujoco.mj_forward(env.model, env.data)
        assert env._arms_touch() == enabled
        _, _, _, _, info = env.step(env.q_true())
        assert info["arm_contact_ever"] == enabled
        assert not env.reset(seed=37)[1]["arm_contact_ever"]
    finally:
        env.close()


@pytest.mark.parametrize("rate", [20, 30])
def test_simulated_time_and_stability_preserve_seconds(rate):
    env = make_env("stack", render=False, control_hz=rate)
    try:
        env.reset(seed=1)
        start = env.data.time
        for i in range(rate):
            env.step(env.q_measured())
            assert abs(env.data.time - start - (i+1)/rate) < env.model.opt.timestep
        assert env.max_steps == 20 * rate
        green = env.cube_pose("green")[0]
        env._set_cube("red", green + [0, 0, .02995], 0.)
        mujoco.mj_forward(env.model, env.data)
        for _ in range(100):
            mujoco.mj_step(env.model, env.data)
        env._stable = 0
        for _ in range(rate // 2 - 1):
            assert not env._check_success()
        assert env._check_success()
    finally:
        env.close()


def test_reset_home_observation_latency_and_cube_clearance():
    env = make_env("stack", render=False, perturb=PerturbConfig(obs_latency_steps=1))
    try:
        home = load_profile().arms["right"].to_ik([3.14, -93.87, 92.35, 71.37, 3.92, 22.72])
        options = {"start_state": {"right": home}}
        obs, info = env.reset(seed=37, options=options)
        np.testing.assert_allclose(obs["state"]["right_arm"], home, atol=.003)
        assert not any(info["priv"]["right_touch_" + c] for c in ("green", "red"))
        nxt, *_ = env.step(np.tile(HOME, 2))
        np.testing.assert_array_equal(nxt["state"]["right_arm"], obs["state"]["right_arm"])
        again, info2 = env.reset(seed=37, options=options)
        np.testing.assert_array_equal(again["state"]["right_arm"], obs["state"]["right_arm"])
        assert info["reset_resamples"] == info2["reset_resamples"]
        with pytest.raises(ValueError):
            env.step(np.full(12, np.nan))
    finally:
        env.close()


def test_sort_uses_rotated_cube_footprint():
    env = make_env("sort", render=False)
    try:
        env.reset(seed=7)
        x0, _, y0, y1 = layout.BOXES["right"]
        pos = np.array([x0 + .017, (y0+y1)/2, .015])
        for yaw, expected in ((0., True), (np.pi/4, False)):
            env._set_cube("red", pos, yaw)
            mujoco.mj_forward(env.model, env.data)
            assert bool(env._inside_target("red", pos, "right")) == expected
    finally:
        env.close()


@pytest.mark.parametrize("task", ["lift", "stack", "sort"])
def test_reset_valid_observation_footprint_and_first_command(task):
    from learn.joint_space import bounded_chunk
    for perturb in (PerturbConfig.none(), PerturbConfig.real(), PerturbConfig.hard()):
        env = make_env(task, render=False, perturb=perturb)
        try:
            for seed in range(101000, 101050):
                obs, _ = env.reset(seed=seed)
                assert env.observation_space.contains(obs)
                q = env.q_measured()
                a = bounded_chunk(q[None], q, task != "sort")[0]
                assert np.isfinite(a).all()
                for c in env.active_cubes:
                    assert env._inside_target(c, env.cube_pose(c)[0],
                                              "middle" if task == "sort" else "right")
        finally:
            env.close()
