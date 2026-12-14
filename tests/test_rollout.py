"""No GPU or renderer needed to verify failure handling and seed resumption."""
from unittest.mock import Mock, patch

import numpy as np
import pytest

from cluster.rollout import evaluate, run_episode


def test_progress_follows_completed_steps_and_never_sends_privileged_info():
    env = Mock(task="lift", max_steps=3, joint_offset=np.zeros(12), jlo=-np.ones(12), jhi=np.ones(12))
    obs = {"state": {}, "images": {}, "prompt": "lift"}
    info = {"priv": {"right_touch_red": False, "right_grasp_red": False, "red_bottom_z": .001},
            "arm_contact_ever": False}
    env.reset.return_value = obs, info
    env.step.side_effect = [(obs, 0., False, i == 3, info) for i in range(1, 4)]
    policy = Mock(diagnostics={})
    policy.get_action.return_value = np.zeros((2, 12))
    progress = []
    with patch("cluster.rollout.time.monotonic", side_effect=[0., 1., 6., 6., 12., 12., 12.]):
        row = run_episode(env, policy, 42, on_progress=lambda seed, step: progress.append((seed, step)))
    assert progress == [(42, 2), (42, 3)]
    assert row["steps"] == 3 and row["timeout"] and not row["success"]
    assert policy.get_action.call_count == 2
    assert all(args.args == (obs,) for args in policy.get_action.call_args_list)


def test_crash_is_not_a_failure_and_resume_skips_only_completed_seeds(tmp_path):
    ckpt = tmp_path / "weights"
    ckpt.write_bytes(b"fixture")
    out = tmp_path / "replay"
    row = dict(seed=11, steps=4, success=True, clipped_steps=0, objects={}, arm_contact=False)

    def replay():
        return evaluate("lift", ckpt, out, "nominal", [11, 12], "smoke", device="cpu", watchdog=0)

    with patch("cluster.rollout.so101sim.make_env") as env, patch("cluster.rollout.IsolatedPolicy") as model, \
            patch("cluster.rollout.run_episode", side_effect=[row, RuntimeError("readback failed"),
                                                            dict(row, seed=12, success=False)]) as run:
        with pytest.raises(RuntimeError, match="readback failed"):
            replay()
        assert not (out / "nominal.json").exists()
        assert not (out / "episodes/nominal/12.json").exists()
        model.return_value.close.assert_called_once()
        env.return_value.close.assert_called_once()
        assert replay()["successes"] == 1
        assert [c.args[2] for c in run.call_args_list] == [11, 12, 12]
        assert replay()["episodes"] == 2
        assert run.call_count == 3 and env.call_count == 2
        ckpt.write_bytes(b"other")
        with pytest.raises(ValueError, match="Recipe changed"):
            replay()
