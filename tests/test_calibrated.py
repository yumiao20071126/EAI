"""No GPU or course recordings are required for these regression checks."""
from collections import Counter
from dataclasses import replace
import json
from unittest.mock import patch

import numpy as np
import pytest

from cluster.calibrated import CalibratedEnv, SortTeacher, load_bank, make_expert
from cluster.quality import audit
from cluster.real_profile import VERSION, training_id
from cluster.train_suite import Suite
from learn.collect import CollectConfig, collect
from learn.common import DEFAULT_CAMERAS, pack_jpegs
from learn.joint_space import bounded_chunk
from learn.provenance import collection_key
from so101sim import HOME, PerturbConfig


def fixture(path, task="lift", episode=1):
    q = np.tile(HOME, 2)
    q[6:] = np.r_[np.deg2rad([3., -103., 83., 72., 4.]), -.11]
    if task == "sort":
        q[:6] = q[6:]
    y = -.3 if task == "sort" else -.48
    cubes = [[.225, y, .31]]
    if task != "lift":
        cubes.append([.29, y, -.1])
    row = dict(episode=episode, q=q.tolist(), front=[.28, -.32, .38, -1.],
               cubes=cubes, rgb={"red": [200, 60, 73]})
    path.write_text(json.dumps(dict(schema=VERSION, task=task, records=[row])))
    return path


def test_reject_wrong_bank_leakage_and_stale_profile(tmp_path):
    path = fixture(tmp_path / "bank.json")
    with pytest.raises(ValueError):
        load_bank(path, "sort")
    cfg = CollectConfig(backend="cluster.calibrated", reset_bank=str(path))
    before = collection_key(cfg)
    fixture(path, episode=5)
    assert collection_key(cfg) != before
    with pytest.raises(ValueError, match="held-out"):
        load_bank(path, "lift")
    assert not any(training_id("sort", i) for i in (-1, 0, 4, 18, 29, 35))
    with pytest.raises(ValueError, match="reset bank"):
        collect(replace(cfg, reset_bank=None))


@pytest.mark.parametrize("task", ["lift", "stack", "sort"])
def test_calibrated_restarts_and_layout_coverage(tmp_path, task):
    path = fixture(tmp_path / "bank.json", task)
    env = CalibratedEnv(task=task, reset_bank=path, render=False, perturb=PerturbConfig.real())
    try:
        kinds, modes = Counter(), Counter()
        first = None
        for seed in range(20):
            obs, info = env.reset(seed=seed)
            if seed == 0:
                first = (env.episode_metadata(), env.q_measured(), env.cube_pose("red")[0])
            kinds[env.source] += 1
            modes[env.layout_mode] += 1
            assert not info["arm_contact_ever"]
            assert env.observation_space.contains(obs)
            q = env.q_measured()
            assert np.isfinite(bounded_chunk(q[None], q, task != "sort")).all()
            assert not any(env._on_table(s) for s in env.qadr)
            for c in env.active_cubes:
                box = "middle" if task == "sort" else "right"
                assert env._inside_target(c, env.cube_pose(c)[0], box)
                bid = env.cube_bid[c]
                m = env.model.body_mass[bid]
                assert .012 <= m <= .018
                np.testing.assert_allclose(env.model.body_inertia[bid], m * (2*env.cube_half[c])**2 / 6)
            if env.source == "recorded":
                assert env.domain["projection_deg"] > 0
                assert np.rad2deg(q[8]) > 65
                assert env.domain["episode"] == 1
            if env.source == "home":
                np.testing.assert_allclose(env.model.actuator_forcerange, env._nom_force)
                assert env.model.body_mass[env.cube_bid["red"]] == .015
        assert kinds == {"recorded": 14, "v2": 2, "home": 4}
        assert modes["recorded"] == 8 and modes["uniform"] == modes["edge"] == 4
        assert modes["corner" if task == "lift" else "near"] == 4
        env.reset(seed=0)
        assert env.episode_metadata() == first[0]
        np.testing.assert_array_equal(env.q_measured(), first[1])
        np.testing.assert_array_equal(env.cube_pose("red")[0], first[2])
    finally:
        env.close()


def test_effective_pad_friction_changes_at_contact(tmp_path):
    env = CalibratedEnv(task="lift", reset_bank=fixture(tmp_path/"bank.json"), render=False)
    values = []
    try:
        teacher = make_expert("lift")
        for seed in range(5):
            env.reset(seed=seed)
            teacher.reset(env)
            for _ in range(env.max_steps):
                _, _, done, timeout, _ = env.step(teacher.act(env))
                for c in env.data.contact:
                    if env.cube_gid["red"] in c.geom and set(c.geom).intersection(env.pad_gid["right"]):
                        assert c.friction[0] == pytest.approx(env.domain["right_pad_mu"])
                        values.append(float(c.friction[0]))
                if done or timeout:
                    break
        assert len(set(values)) >= 2
    finally:
        env.close()


def test_sort_handover_and_rotated_footprint():
    teacher = make_expert("sort", "handover")
    assert isinstance(teacher, SortTeacher)
    priv = dict(left_grasp_green=False, red_pos=[.25, -.49, .015], red_half=.015,
                red_quat=[1., 0., 0., 0.], right_touch_red=False, right_ee_pos=[.25, -.49, .15])
    assert teacher._left_may_go(priv)
    assert not teacher._left_may_go(dict(priv, right_touch_red=True))
    assert not teacher._left_may_go(dict(priv, right_ee_pos=[.25, -.32, .15]))
    assert not teacher._left_may_go(dict(priv, red_pos=[.186, -.49, .015],
                                          red_quat=[np.cos(np.pi/8), 0., 0., np.sin(np.pi/8)]))


def test_audit_detects_corrupt_jpeg_and_excludes_collisions(tmp_path):
    cfg = CollectConfig(task="lift", num_episodes=2, out_dir=str(tmp_path), image_size=(16, 20))
    image = np.arange(16*20*3, dtype=np.uint8).reshape(16, 20, 3)
    cams = DEFAULT_CAMERAS["lift"]
    domain = dict(source="recorded", episode=1, layout="recorded", latency_steps=0,
                  repeated_frames=0, right_pad_mu=1., red_kg=.015)
    q = np.zeros((2, 12))
    sample = dict(task="lift", actor="dart", cameras=cams, steps=2, action=q, state=q,
                  expert_action=q, domain_json=json.dumps(domain), success=True)
    for cam in cams:
        sample["jpg_"+cam], sample["jpg_"+cam+"_off"] = pack_jpegs([image, image])
    for i in range(2):
        np.savez(tmp_path/f"ep_{i:06d}.npz", **sample, seed=i, arm_contact=bool(i))
    assert audit(cfg)["accepted"] == [0]
    sample["jpg_front"][-1] = 0
    np.savez(tmp_path/"ep_000000.npz", **sample, seed=0, arm_contact=False)
    with pytest.raises(ValueError, match="Truncated"):
        audit(cfg)


def test_calibrated_backend_only_for_requested_stages(tmp_path):
    bank = fixture(tmp_path/"bank.json", "sort")
    suite = Suite("sort", tmp_path/"work", tmp_path/"out", run_id="new", reset_bank=bank)
    with patch("cluster.train_suite.collect", return_value={"errors": 0, "episodes": 400}) as run, \
            patch("cluster.quality.audit", return_value={}) as check:
        suite.demos("servo", dynamics=True)
        config = run.call_args.args[0]
        assert (config.backend, config.reset_bank, config.expert_variant) == ("cluster.calibrated", str(bank), "handover")
        check.assert_called_once_with(config)
        suite.demos("plain")
        assert run.call_args.args[0].backend == "so101sim"
        assert run.call_args.args[0].reset_bank is None
