"""Sort regressions, runnable without a renderer, checkpoint, or Slurm installation."""
import os
from pathlib import Path
import subprocess
from unittest.mock import Mock, patch

import numpy as np
import pytest

from cluster.calibrated import V2
from cluster.sort_repair import BASE, SEEDS, original_dagger
from cluster.train_suite import Suite
from learn import collect
from learn.joint_space import STEP, limits
from sim2real.calibration import load_profile
from so101sim import PerturbConfig, make_env


def test_v2_jaw_stop_only_for_valid_measured_reset():
    profile = load_profile()
    home = {s: profile.arms[s].to_ik(q) for s, q in V2["sort"].items()}
    env = make_env("sort", render=False, control_hz=30, perturb=PerturbConfig.real())
    try:
        with pytest.raises(ValueError, match="URDF limits"):
            env.reset(seed=101005, options={"start_state": home})
        offset = env.joint_offset.copy()
        options = dict(start_state=home, allow_jaw_stop=True)
        obs, info = env.reset(seed=101005, options=options)
        assert info["reset_jaw_stop_deg"] == {"left": pytest.approx(.033284, abs=1e-5)}
        np.testing.assert_array_equal(env.joint_offset, offset)
        assert obs["state"]["left_arm"][5] == pytest.approx(env.jlo[5] + offset[5], abs=1e-5)
        assert env.reset(seed=101004, options=options)[1]["reset_jaw_stop_deg"] == {}
        for index in (3, 5):
            invalid = home["left"].copy()
            invalid[index] = -5.
            with pytest.raises(ValueError, match="URDF limits"):
                env.reset(seed=101005, options=dict(start_state={"left": invalid}, allow_jaw_stop=True))
    finally:
        env.close()


def test_v2_paired_50_scene_resets_preserve_valid_homes():
    profile = load_profile()
    home = {s: profile.arms[s].to_ik(q) for s, q in V2["sort"].items()}
    corrections = []
    for config in (PerturbConfig.none(), PerturbConfig.real()):
        env = make_env("sort", render=False, control_hz=30, perturb=config)
        try:
            for seed in range(101000, 101050):
                obs, info = env.reset(seed=seed, options=dict(start_state=home, allow_jaw_stop=True))
                assert not info["arm_contact_ever"]
                if info["reset_jaw_stop_deg"]:
                    corrections.append(seed)
                else:
                    reference = env.reset(seed=seed, options={"start_state": home})[0]
                    for key, q in obs["state"].items():
                        np.testing.assert_array_equal(q, reference["state"][key])
        finally:
            env.close()
    assert corrections == [101005]


@pytest.mark.parametrize("seed", SEEDS)
def test_original_dagger_teacher_handover_without_reset_bank(tmp_path, seed):
    student = Mock(corrected=True, right_only=False, bounds=limits())
    env, teacher = Mock(spec=["reset", "step"]), Mock()
    obs = {"images": {"front": np.zeros((8, 8, 3), np.uint8)},
           "state": {"left_arm": np.zeros(6), "right_arm": np.zeros(6)}}
    env.reset.return_value = obs, {}
    env.step.side_effect = [(obs, 0, False, False, {}), (obs, 0, True, False, {})]
    desired = np.zeros(12)
    desired[3] = np.deg2rad(95.32)
    teacher.act.return_value = desired
    cfg = collect.CollectConfig(task="sort", actor="mixture", beta=1., seed_start=seed,
        student_ckpt="mock", backend="cluster.dynamics", num_episodes=1,
        store_aux=False, image_size=(8, 8), img_format="raw")
    job = collect._jobs(cfg, tmp_path)[0]
    with patch.dict(collect._W, {"task": "sort", "cameras": ("front",), "reset_bank": None}), \
            patch.object(collect, "_get_student", return_value=student), \
            patch.object(collect, "_get_expert", return_value=teacher), \
            patch.object(collect, "_get_env", return_value=env):
        collect.run_episode(job)
    with np.load(job["out_path"]) as ep:
        assert np.all(ep["action"][:, 3] <= STEP[3] + 1e-6)
        np.testing.assert_allclose(ep["action"], [call.args[0] for call in student.record_override.call_args_list])
        np.testing.assert_allclose(ep["action"], [call.args[0] for call in env.step.call_args_list])
        np.testing.assert_allclose(ep["expert_action"][:, 3], desired[3])


def test_recovery_never_uses_original_as_output(tmp_path):
    suite = Suite("sort", tmp_path/"work", tmp_path/"out")
    with pytest.raises(ValueError, match="separate"):
        original_dagger(suite, tmp_path)


def test_repair_submits_only_sort_and_respects_dependencies(tmp_path):
    script = Path(__file__).resolve().parents[1] / "cluster/submit_sort_repair.sh"
    source = tmp_path / "original"
    root = tmp_path / "repair"
    for path in (source/"REVISION", root/"BASE_REVISION", root/"robot_console/scripts/robot_console.py",
                 source/"work/joint-path-v2/sort/models/servo144/ckpt_last.pt"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(BASE + "\n")
    fake = root / "sbatch"
    fake.write_text('#!/bin/bash\necho "$@" >> calls\nwc -l < calls | tr -d " "\n')
    fake.chmod(0o700)
    def launch():
        return subprocess.run(["bash", str(script), str(source)], cwd=root,
                              env=dict(os.environ, PATH=f"{root}:/usr/bin:/bin"),
                              capture_output=True, text=True)
    assert launch().returncode == 0
    jobs = [line.split("\t") for line in (root/"submitted.tsv").read_text().splitlines()]
    assert len(jobs) == 9
    parents = {name: parent for name, job, parent in jobs}
    expected = {"repair-dagger1": "", "repair-ik": "", "dagger2": "1", "mixed144": "3",
                "finetune144": "3", "eval-dagger2": "3", "eval-mixed144": "4",
                "eval-finetune144": "5", "hybrid": "4"}
    assert parents == expected
    for (name, job, parent), cmd in zip(jobs, (root/"calls").read_text().splitlines()):
        assert "--array=2 " in cmd and cmd.endswith("cluster/train.sbatch " + name)
        if parent:
            assert f"--dependency=afterok:{parent} " in cmd
    assert launch().returncode != 0
    assert len((root/"calls").read_text().splitlines()) == 9
