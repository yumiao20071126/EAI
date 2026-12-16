"""Single-GPU Track 1 experiments on a workstation with prepared course data."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
import multiprocessing as mp
from pathlib import Path

from cluster.console_benchmark import benchmark
from cluster.final_stage import fit_stage, verified
from cluster.rollout import evaluate
from cluster.train_suite import Suite, offline, parameters
from learn.common import TASKS, setup_env_vars, write_json
from learn.provenance import cached_training, finish_training
from learn.train import train_subprocess


WORK = Path("work/real-start-v1")
RESULTS = Path("results")


def stack_labels():
    real = WORK / "stack/real"
    parent = Path("checkpoints/track1-round1/dagger2/stack/ckpt_last.pt")
    root = RESULTS / "stack-labels"
    checkpoints = {"parent": parent}
    splits = []
    for target in ("motion", "bounded"):
        cfg = parameters("stack", [real / "train"], root / target, init=parent,
                         epochs=10, lr=8e-5, joint_targets=target)
        # Each arm of the comparison fits statistics on its own training targets.
        cfg = replace(cfg, keep_stats=False, max_steps=1950)
        result = cached_training(cfg)
        if result is None:
            result = train_subprocess(cfg)
            finish_training(cfg, result)
        meta = result["meta"]
        if result["steps"] != 1950 or meta["device"] != "cuda:0":
            raise RuntimeError("Incomplete Stack label training")
        splits.append((meta["val_episode_seeds"], meta["train_frames"], meta["val_frames"]))
        checkpoints[target] = Path(result["ckpt"])
    if splits[0] != splits[1]:
        raise ValueError("Stack training and validation splits differ")

    # Release the scoring CUDA context before opening EGL in the parent.
    with ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn")) as pool:
        for name, ckpt in checkpoints.items():
            score = pool.submit(offline, "stack", ckpt, real / "heldout").result()
            write_json(root / name / "heldout.json", score)
    for name, ckpt in checkpoints.items():
        evaluate("stack", ckpt, root / name, "nominal", range(121000, 121050),
                 name, device="cpu")


def calibrated(task):
    folder = WORK / task
    bank = folder / "profiles" / f"{task}.json"
    resets = json.loads((folder / "reset_audit.json").read_text())[task]
    if resets["resets_checked"] != (700 if task == "sort" else 600):
        raise ValueError(f"Incomplete reset audit for {task}")
    suite = Suite(task, WORK.parent, RESULTS, WORK.name, reset_bank=bank)
    for name in ("servo144", "dagger1", "dagger2", "mixed144", "finetune144"):
        fit_stage(suite, name)
        print("Trained", task, name, flush=True)
    for name in ("mixed144", "dagger2", "servo144", "finetune144"):
        suite.benchmark(name, verified(suite, name), with_real=True)
    benchmark(suite, "hybrid", verified(suite, "mixed144"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=(*TASKS, "stack-labels"))
    experiment = parser.parse_args().experiment
    setup_env_vars(1, pick_egl_device=False)
    if experiment == "stack-labels":
        stack_labels()
    else:
        calibrated(experiment)
    print("Completed", experiment, flush=True)
