"""Regression tests for trajectory targets, deployment and checkpoint reuse."""
import dataclasses
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

from cluster.train_suite import Suite, offline, parameters
from learn.dataset import ChunkDataset, DataConfig, Normalizer, from_rel
from learn.joint_space import PROTOCOL, STEP, UnreachableReset, bounded_chunk, corrected_episode, limits
from learn.policy import LearnedPolicy
from learn.provenance import cached_training, finish_training, guard
from learn.train import recovery_sample
from sim2real.adapter import DummyPolicy, DummyPolicyConfig


def episode(path, seed, length=8, actor="real", contact=False, jump=False, initial=0.):
    image = np.zeros((length, 16, 20, 3), np.uint8)
    state = np.zeros((length, 12), np.float32)
    state[0, 7] = initial
    if jump:
        state[3, 6] = 1.
    targets = state.copy()
    targets[:, 6] = .4 if seed == 1 else -.4
    np.savez(path / f"ep_{seed}.npz", state=state, task="lift", seed=seed, actor=actor, arm_contact=contact,
             steps=length, success=True, cameras=["front", "right_wrist"],
             img_front=image, img_right_wrist=image, expert_action=targets)


@pytest.mark.parametrize("task", ["lift", "stack", "sort"])
@pytest.mark.parametrize("motion", [False, True])
def test_limit_invariants(task, motion):
    rng = np.random.default_rng(19)
    measured = rng.normal(size=(80, 12))
    wanted = rng.normal(size=(80, 12))
    q, commands = corrected_episode(measured, wanted, task, use_motion=motion)
    active = slice(6, None) if task != "sort" else slice(None)
    lo, hi = limits()
    assert np.all(commands[:, active] >= lo[active] - 1e-6)
    assert np.all(commands[:, active] <= hi[active] + 1e-6)
    assert np.all(np.abs(np.diff(np.vstack([q[0], commands]), axis=0)) <= STEP + 1e-6)
    prev = None
    for i in range(0, len(q), 2):
        out = bounded_chunk(commands[i:i+2], q[i], task != "sort", previous=prev)
        np.testing.assert_allclose(out, commands[i:i+2], atol=1e-6)
        prev = out[-1]


def test_impossible_first_move_fails_closed():
    measured = np.zeros(12)
    measured[3] = np.deg2rad(95)
    with pytest.raises(ValueError, match="reset required"):
        bounded_chunk(np.zeros((1, 12)), measured, False)
    with pytest.raises(ValueError):
        bounded_chunk(np.full((1, 12), np.nan), measured, True)


def test_motion_keeps_jaw_commands_and_ends_at_final_observation():
    s = np.zeros((3, 12))
    s[:, 6] = [0, .025, .04]
    u = np.zeros_like(s)
    u[:, 11] = [0, .12, .14]
    _, a = corrected_episode(s, u, "lift", use_motion=True)
    np.testing.assert_allclose(a[:, 6], [.025, .04, .04])
    np.testing.assert_allclose(a[:, 11], u[:, 11])


def test_dataset_resets_previous_command_and_masks_overspeed(tmp_path):
    episode(tmp_path, 1, jump=True)
    episode(tmp_path, 2)
    ds = ChunkDataset([tmp_path], DataConfig(joint_targets="bounded", chunk=3))
    assert ds.actions[0, 6] == pytest.approx(STEP[6])
    assert ds.actions[8, 6] == pytest.approx(-STEP[6])
    assert ds.chunk_idx[7].tolist() == [7, 7, 7]
    assert ds.actions[7, 6] > 0
    assert not ds.reachable[3] and 3 not in ds.sample_idx
    assert ds.loss_mask([2]).tolist() == [[True, False, True]]
    with pytest.raises(ValueError, match="Integrated"):
        ChunkDataset([tmp_path], DataConfig(joint_targets="bounded", chunk_target="integrated"))


def test_collision_filter_keeps_dagger_recovery_and_clean_expert(tmp_path):
    for n, actor in enumerate(("dart", "expert", "mixture", "expert")):
        episode(tmp_path, n, actor=actor, contact=n < 3)
    ds = ChunkDataset([tmp_path], DataConfig(joint_targets="motion"))
    assert [r["seed"] for r in ds.ep_meta] == [2, 3]
    # Sim data retains the corrective expert labels, even for a stationary student.
    assert ds.actions[0, 6] == pytest.approx(-STEP[6])


def test_recovery_jitter_preserves_absolute_targets_and_first_slew():
    bounds = tuple(torch.tensor(v, dtype=torch.float32) for v in (*limits(), STEP))
    lo, hi, step = bounds
    state = torch.zeros((2, 12))
    state[0, 7] = hi[7]
    rel = torch.zeros((2, 3, 12))
    rel[:, 0, 6] = step[6]
    rel[:, :, 11] = .5
    noise = torch.stack((torch.ones(12), -torch.ones(12)))
    q, r = recovery_sample(state, rel, noise, True, bounds)
    torch.testing.assert_close(from_rel(r, q), from_rel(rel, state))
    assert torch.all((q >= lo) & (q <= hi)) and torch.all(r[:, 0, 6:11].abs() <= step[6:11] + 1e-6)
    assert torch.equal(q[:, :6], state[:, :6]) and torch.equal(q[:, 11], state[:, 11])
    assert not torch.equal(q, state)


def fake_policy(temporal=False):
    p = LearnedPolicy.__new__(LearnedPolicy)
    p.model = lambda rgb, q, tid: {"action": torch.ones((1, 4, 12)) * .6}
    p.device = torch.device("cpu")
    p.cameras = ("front",)
    p.image_size = (16, 20)
    p.norm = Normalizer(dict(state_mean=np.zeros(12), state_std=np.ones(12),
                             act_mean=np.zeros((4, 12)), act_std=np.ones((4, 12))))
    p.K, p.n_exec, p.temporal_ensemble, p.te_m, p.te_window = 4, 2, temporal, .1, 4
    p.corrected, p.right_only, p.default_task, p.joint_targets = True, True, "lift", "bounded"
    p.bounds = limits()
    p.reset()
    return p


def obs(x):
    q = np.zeros(6)
    q[0] = x
    return {"images": {"front": np.zeros((16, 20, 3), np.uint8)},
            "state": {"left_arm": np.zeros(6), "right_arm": q}}


@pytest.mark.parametrize("method", ["chunk", "step", "ensemble"])
def test_policy_remembers_last_issued_target_across_queries(method):
    p = fake_policy(method == "ensemble")
    issued = []
    for x in [0., .9, -.9, .7]:
        if method == "step":
            issued.extend([p.step(obs(x)), p.step(obs(x))])
        else:
            issued.extend(p.get_action(obs(x)))
    assert np.all(np.abs(np.diff(np.array(issued), axis=0)) <= STEP + 1e-6)
    assert not np.any(np.asarray(issued)[:, :6])
    p.reset()
    assert p.step(obs(0.))[6] == pytest.approx(STEP[6])
    override = np.zeros(12)
    override[6] = -.4
    p.record_override(override)
    assert abs(p.step(obs(.6))[6] - override[6]) <= STEP[6] + 1e-6


def test_offline_measures_emitted_chunks_resets_and_trims_padding(tmp_path):
    episode(tmp_path, 1, length=3)
    episode(tmp_path, 2, length=3)
    # The second target has an error, the next first target does not.
    class Replay:
        cameras = ("front", "right_wrist")
        meta = {}
        image_size = (16, 20)
        corrected = False
        joint_targets = "original"
        resets = 0

        def reset(self):
            self.resets += 1

        def get_action(self, observation):
            actions = np.zeros((2, 12))
            actions[:, 6] = .4 if self.resets == 1 else -.4
            actions[1, 11] = .15
            return actions

    replay = Replay()
    with patch("cluster.train_suite.LearnedPolicy", return_value=replay):
        result = offline("lift", tmp_path / "dummy", tmp_path, device="cpu")
    assert replay.resets == 2
    assert result["frames"] == 6
    assert result["jaw_mae_rad"] == pytest.approx(.05)
    assert result["arm_mae_deg"] < 1e-5


def test_offline_preserves_raw_anchor_and_keeps_labels_aligned(tmp_path):
    p = fake_policy()
    p.cameras = ("front", "right_wrist")
    p.meta = {"task": "lift"}
    episode(tmp_path, 1, length=5, initial=limits()[0][7] - STEP[7] - .01)
    with patch("cluster.train_suite.LearnedPolicy", return_value=p):
        rejected = offline("lift", "fake", tmp_path, device="cpu")
        assert rejected["rejected_resets"] == [{"episode": 1, "frames": 5, "joints": [7]}]
        assert rejected["episodes"] == rejected["frames"] == 0
        assert rejected["arm_mae_deg"] is None
        json.dumps(rejected, allow_nan=False)
        episode(tmp_path, 2, length=7, jump=True)
        combined = offline("lift", "fake", tmp_path, device="cpu")
        assert combined["episodes"] == 1 and combined["total_episodes"] == 2
        assert combined["rejected_frames"] == 5 and combined["masked_frames"] == 1
        assert combined["frames"] == 6 and combined["emitted_frames"] == 7
        assert combined["total_frames"] == 12
        clean = tmp_path / "clean"
        clean.mkdir()
        episode(clean, 2, length=7, jump=True)
        only = offline("lift", "fake", clean, device="cpu")
        for k in ("arm_mae_deg", "jaw_mae_rad", "vs_original_commands", "all_emitted_vs_original"):
            assert combined[k] == only[k]


def test_offline_exposes_unrelated_or_mid_episode_errors(tmp_path):
    episode(tmp_path, 1)
    p = fake_policy()
    p.cameras = ("front", "right_wrist")
    p.meta = {}
    with patch("cluster.train_suite.LearnedPolicy", return_value=p):
        with patch.object(p, "get_action", side_effect=ValueError("bad camera")), pytest.raises(ValueError, match="bad camera"):
            offline("lift", "fake", tmp_path, device="cpu")
        with patch.object(p, "get_action", side_effect=[np.zeros((2, 12)), UnreachableReset([7])]), pytest.raises(UnreachableReset):
            offline("lift", "fake", tmp_path, device="cpu")


def test_training_provenance_rejects_config_data_or_weights_changes(tmp_path):
    paths = tmp_path / "data"
    paths.mkdir()
    episode(paths, 1)
    cfg = parameters("stack", [paths], tmp_path / "model")
    assert cfg.data.joint_targets == "motion" and cfg.recovery_noise_rad > 0
    assert not cached_training(cfg)
    folder = Path(cfg.out_dir)
    for name in ("ckpt_last.pt", "ckpt_best.pt", "log.json"):
        (folder / name).write_bytes(b"test fixture")
    (folder / "config.json").write_text(json.dumps({"train": dataclasses.asdict(cfg)}))
    result = {"steps": 10, "meta": {"device": "cuda:0"}}
    finish_training(cfg, result)
    assert cached_training(cfg) == result
    with pytest.raises(ValueError, match="Recipe changed"):
        cached_training(dataclasses.replace(cfg, epochs=7))
    (folder / "ckpt_last.pt").write_bytes(b"modified")
    with pytest.raises(ValueError, match="mismatch"):
        cached_training(cfg)
    episode(paths, 2)
    with pytest.raises(ValueError, match="Recipe changed"):
        cached_training(cfg)


def test_new_suite_isolated_from_legacy_outputs(tmp_path):
    suite = Suite("lift", tmp_path / "work", tmp_path / "results")
    assert suite.work == tmp_path / "work" / PROTOCOL / "lift"
    assert suite.real == tmp_path / "work" / PROTOCOL / "lift/real"
    assert suite.output == tmp_path / "results" / PROTOCOL / "lift"
    with pytest.raises(ValueError):
        Suite("lift", tmp_path, tmp_path, "../outside")
    old = tmp_path / "old"
    old.mkdir()
    (old / "ckpt_last.pt").touch()
    with pytest.raises(ValueError, match="No provenance"):
        guard(old, {"run": "new"})
    with pytest.raises(ValueError, match="Missing verified"):
        suite.mixed_suite()


def test_hybrid_requires_task_specific_weights(tmp_path):
    policy = DummyPolicy(DummyPolicyConfig(strategy="hybrid", checkpoint_dir=str(tmp_path)))
    with pytest.raises(FileNotFoundError, match="Missing stack"):
        policy._build_policy("stack")
    with pytest.raises(ValueError, match="TRACK1_POLICY"):
        DummyPolicy(DummyPolicyConfig(strategy="unknown"))
