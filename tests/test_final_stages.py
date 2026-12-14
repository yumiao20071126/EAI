"""Exercise the scheduler graph without connecting to Slurm."""
from pathlib import Path
import os
import subprocess

from cluster.final_stage import recipe
from cluster.train_suite import Suite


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


def test_final_graph_waits_for_gpu_check_and_rejects_duplicates(tmp_path):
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
        return subprocess.run(["bash", str(script), "42"], cwd=tmp_path,
                              env=dict(os.environ, PATH=f"{tmp_path}:/bin:/usr/bin", HOME=str(tmp_path)),
                              capture_output=True, text=True)
    assert run().returncode != 0 and not (tmp_path / "submissions").exists()
    (tmp_path / "logs/eai-gl-check-42.log").write_text("EAI_RENDER_PROBE_OK\n")
    result = run()
    assert result.returncode == 0, result.stderr
    entries = [line.split("\t") for line in (tmp_path / "submitted.tsv").read_text().splitlines()]
    jobs = {name: jid for name, jid, parents in entries}
    calls = (tmp_path / "submissions").read_text().splitlines()
    assert len(entries) == len(calls) == 17
    for name, jid, parents in entries:
        call = calls[int(jid) - 1]
        if parents:
            assert f"--dependency=aftercorr:{parents} " in call
    dep = {name: parents for name, jid, parents in entries}
    assert dep["hybrid"] == jobs["mixed144"]
    assert dep["mixed144"] == dep["finetune144"] == jobs["dagger2"] + ":" + jobs["prepare"]
    assert dep["dagger2"] == jobs["dagger1"] and dep["dagger1"] == jobs["servo144"]
    assert run().returncode != 0 and len((tmp_path / "submissions").read_text().splitlines()) == 17
