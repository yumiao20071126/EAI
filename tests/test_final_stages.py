"""Exercise the scheduler graph without connecting to Slurm."""
from pathlib import Path
import os
import subprocess
from unittest.mock import patch

import pytest

from cluster.final_stage import recipe
from cluster.train_suite import Suite


def test_benchmarks_separate_cuda_scoring_from_egl(tmp_path):
    suite = Suite("stack", tmp_path / "work", tmp_path / "results")
    with patch("cluster.train_suite.ProcessPoolExecutor") as pool, \
            patch("cluster.train_suite.subprocess.run") as launch:
        pool.return_value.__enter__.return_value.submit.return_value.result.return_value = {"frames": 4}
        launch.return_value.returncode = 0
        suite.benchmark("mixed144", tmp_path / "checkpoint.pt", with_real=True)
        assert pool.return_value.__exit__.called
        assert launch.call_count == 3
        assert all("--cpu-policy" in call.args[0] for call in launch.call_args_list)
    assert (suite.output / "mixed144/heldout.json").is_file()


def test_transfer_runs_share_the_verified_parent_but_not_their_data(tmp_path):
    suite = Suite("sort", tmp_path / "work", tmp_path / "results")
    real_data, _ = recipe(suite, "real144")
    mixed_data, mixed = recipe(suite, "mixed144")
    tuning_data, tuning = recipe(suite, "finetune144")
    assert mixed == tuning and mixed["init"] == suite.work / "models/dagger2/ckpt_last.pt"
    assert real_data == tuning_data == [suite.real / "train"]
    assert mixed_data == [suite.work / "sim/servo", *real_data]
    paths, init = recipe(suite, "dagger2")
    assert [p.name for p in paths] == ["servo", "rollout1", "rollout2"]
    assert init["init"] == suite.work / "models/dagger1/ckpt_last.pt"


@pytest.mark.parametrize("variant", ["baseline", "calibrated"])
def test_final_graph_waits_for_gpu_check_and_rejects_duplicates(tmp_path, variant):
    script = Path(__file__).resolve().parents[1] / "cluster/submit_final.sh"
    for relative in ("robot_console/scripts/robot_console.py", "logs/eai-gl-check-42.log",
                     f"storage/eai-track1/{tmp_path.name}/dataset.zip"):
        f = tmp_path / relative
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("fixture")
    fake = tmp_path / "sbatch"
    fake.write_text('#!/bin/bash\necho "$@" >> submissions\nwc -l < submissions | tr -d " "\n')
    fake.chmod(0o700)
    def run():
        return subprocess.run(["bash", str(script), "42", variant], cwd=tmp_path,
                              env=dict(os.environ, PATH=f"{tmp_path}:/bin:/usr/bin", HOME=str(tmp_path),
                                       TRACK1_RUN_ID=""),
                              capture_output=True, text=True)
    assert run().returncode != 0 and not (tmp_path / "submissions").exists()
    (tmp_path / "logs/eai-gl-check-42.log").write_text("EAI_RENDER_PROBE_OK\n")
    result = run()
    assert result.returncode == 0, result.stderr
    entries = [line.split("\t") for line in (tmp_path / "submitted.tsv").read_text().splitlines()]
    jobs = {name: jid for name, jid, parents in entries}
    calls = (tmp_path / "submissions").read_text().splitlines()
    assert len(entries) == len(calls) == (11 if variant == "calibrated" else 17)
    for name, jid, parents in entries:
        call = calls[int(jid) - 1]
        if parents:
            assert f"--dependency=aftercorr:{parents} " in call
    dep = {name: parents for name, jid, parents in entries}
    if variant == "calibrated":
        assert dep["servo144"] == jobs["prepare"]
        assert not {"ik", "plain", "real144"}.intersection(jobs)
    else:
        assert not dep["servo144"]
    assert dep["hybrid"] == jobs["mixed144"]
    assert dep["mixed144"] == dep["finetune144"] == jobs["dagger2"] + ":" + jobs["prepare"]
    assert dep["dagger2"] == jobs["dagger1"] and dep["dagger1"] == jobs["servo144"]
    assert run().returncode != 0 and len((tmp_path / "submissions").read_text().splitlines()) == len(calls)
