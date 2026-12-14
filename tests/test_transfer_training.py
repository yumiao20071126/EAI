"""Regression tests for calibrated DAgger, split consistency and mixed training."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cluster.final_stage import recipe
from cluster.train_suite import Suite
from learn.dataset import ChunkDataset, DataConfig
from learn.joint_space import STEP, bounded_chunk, corrected_episode, rollout_labels
from learn.train import action_loss


def write_episode(folder, seed, actor, recording, *, n=4, with_execution=True):
    folder.mkdir(exist_ok=True)
    image = np.zeros((n, 12, 16, 3), np.uint8)
    q = np.zeros((n, 12), np.float32)
    expert = q.copy()
    expert[:, 6] = .4
    domain = dict(source="recorded" if recording is not None else "home", episode=recording)
    history = {}
    if with_execution:
        history = dict(action=q.copy(), src=np.ones(n, dtype=np.uint8) if actor == "student" else np.zeros(n))
    np.savez(folder / f"ep_{seed:06d}.npz", task="lift", seed=seed, actor=actor, success=True, steps=n,
             state=q, expert_action=expert, cameras=["front", "right_wrist"],
             img_front=image, img_right_wrist=image, domain_json=json.dumps(domain), **history)


def test_stable_group_split_across_rollouts_and_real_transfer(tmp_path):
    sim, real, roll = (tmp_path / k for k in ("servo", "real", "rollout"))
    bank = tuple(i for i in range(1, 26) if i % 5)
    for i in bank:
        write_episode(sim, 32000 + i, "dart", i)
        write_episode(real, i, "real", None)
        write_episode(roll, 32600 + i, "student", i)
    for i in range(27, 60):
        write_episode(sim, 32000 + i, "dart", None)
    cfg = DataConfig(recording_bank=bank, joint_targets="motion", executed_anchors=True, exclude_padding=True)
    membership = {}
    for dirs in ([sim], [sim, roll], [sim, real], [real], [real, sim]):
        ds = ChunkDataset(dirs, cfg, verbose=False)
        train, valid = ds.split_episodes(.2, seed=17)
        assert len(valid) and len(train)
        assert not set(ds.ep_id[train]) & set(ds.ep_id[valid])
        for split, indices in enumerate((train, valid)):
            for ep in np.unique(ds.ep_id[indices]):
                m = ds.ep_meta[ep]
                key = ("sim", m["seed"]) if m["recording"] is None else ("real", m["recording"])
                assert membership.setdefault(key, split) == split
    assert sum(membership["real", i] for i in bank) == 4
    write_episode(real, 5, "real", None)
    with pytest.raises(ValueError, match="outside the training bank"):
        ChunkDataset([real], cfg)


def test_no_padding_in_loss_or_normalization(tmp_path):
    write_episode(tmp_path, 3, "dart", 3, n=3)
    ds = ChunkDataset([tmp_path], DataConfig(chunk=5, joint_targets="motion", exclude_padding=True))
    assert ds.loss_mask([1, 2]).tolist() == [[True, True, False, False, False], [True, False, False, False, False]]
    norm = ds.compute_normalizer()
    # Only actual second/third targets contribute. Empty horizons fall back to first-step statistics.
    assert norm.d["act_mean"][1, 6] == pytest.approx(STEP[6])
    assert np.isfinite(norm.d["act_std"]).all()


@pytest.mark.parametrize("task", ["stack", "sort"])
def test_rollout_teacher_follows_actual_student_command(task):
    n = 6
    q = np.zeros((n, 12), np.float32)
    teacher = q.copy()
    teacher[:, 6] = .4
    sent = q.copy()
    sent[:, 6] = [-.08, -.16, -.08, 0, .08, .16]
    previous = np.vstack([q[0], sent[:-1]])
    _, old = corrected_episode(q, teacher, task, use_motion=False)
    assert np.any(np.abs(old - previous)[:, 6] > STEP[6] + 1e-6)
    _, corrected = rollout_labels(q, teacher, sent, task)
    for i in range(n):
        check = bounded_chunk(teacher[i:i+1], q[i], task != "sort", previous=previous[i])
        np.testing.assert_allclose(corrected[i, 6:], check[0, 6:], atol=1e-6)
    sent[2, 6] = .8
    with pytest.raises(ValueError, match="discontinuous"):
        rollout_labels(q, teacher, sent, task)


def test_missing_history_and_student_windows(tmp_path):
    cfg = DataConfig(joint_targets="motion", executed_anchors=True, exclude_padding=True, chunk=3)
    write_episode(tmp_path, 1, "student", 1, with_execution=False)
    with pytest.raises(ValueError, match="history"):
        ChunkDataset([tmp_path], cfg)
    write_episode(tmp_path, 1, "student", 1)
    ds = ChunkDataset([tmp_path], cfg)
    assert ds.loss_mask([0]).tolist() == [[True, False, False]]


def test_domain_order_does_not_resample_or_mix_validation():
    real = np.array([True] * 7 + [False] * 37)
    selected = np.r_[1:7, 10:44]
    ds = SimpleNamespace(real=real)
    def sample():
        return ChunkDataset.mixed_order(ds, selected, np.random.default_rng(17))
    order = sample()
    np.testing.assert_array_equal(np.sort(order), selected)
    np.testing.assert_array_equal(order, sample())
    counts = real[order].reshape(-1, 8).sum(1)
    assert min(counts) == 1 and max(counts) == 2
    with pytest.raises(ValueError):
        ChunkDataset.mixed_order(ds, np.arange(7), np.random.default_rng(17))


def test_weighted_action_loss_ignores_padding_and_domain_frequency():
    # One real target with error 4, six simulated targets with error 2.
    diff = torch.tensor([[4., 99.], [2., 2.], [2., 2.], [2., 2.]])[:, :, None].requires_grad_()
    weights = torch.ones_like(diff)
    weights[0, 1] = 0.
    real = torch.tensor([True, False, False, False])
    assert action_loss(diff, weights, real).item() == pytest.approx(16 / 7)
    loss = action_loss(diff, weights, real, .5)
    assert loss.item() == pytest.approx(3)
    loss.backward()
    assert diff.grad[0, 1].item() == 0 and diff.grad[0].sum().item() == pytest.approx(.5)
    assert diff.grad[1:].sum().item() == pytest.approx(.5)
    assert action_loss(diff, weights, real & False, .5).item() == pytest.approx(16 / 7)


def test_only_calibrated_mixed_recipe_enables_domain_weighting(tmp_path):
    bank = tmp_path / "lift.json"
    bank.write_text(json.dumps(dict(schema="real-start-v1", task="lift",
                                   records=[dict(episode=i, q=[0]*12) for i in (1, 2, 3)])))
    for source in (None, bank):
        suite = Suite("lift", tmp_path / "work", tmp_path / "out", run_id="test", reset_bank=source)
        for name in ("servo144", "dagger1", "dagger2", "mixed144", "finetune144"):
            paths, kwargs = recipe(suite, name)
            cfg = suite.training_config(name, paths, **kwargs)
            assert cfg.real_loss_fraction == (.5 if source and name == "mixed144" else None)
            assert cfg.data.exclude_padding == bool(source)
            assert cfg.data.executed_anchors == bool(source)
            assert cfg.data.recording_bank == ((1, 2, 3) if source else ())
            assert cfg.require_cuda
