"""Small, independently scheduled stages for the final Sim2Real comparisons."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from cluster.train_suite import LOW, TASKS, Suite, parameters
from learn.common import setup_env_vars
from learn.joint_space import PROTOCOL
from learn.provenance import cached_training

MODELS = ("sim96", "sim144", "servo144", "dagger1", "dagger2", "real144", "finetune144", "mixed144")


def recipe(suite, name):
    sim = suite.work / "sim"
    real = suite.real / "train"
    models = suite.work / "models"
    if name in ("sim96", "sim144"):
        return [sim / "plain"], (dict(size=LOW) if name == "sim96" else {})
    if name == "servo144":
        return [sim / "servo"], {}
    if name in ("dagger1", "dagger2"):
        i = int(name[-1])
        paths = [sim / "servo"] + [sim / f"rollout{j}" for j in range(1, i + 1)]
        parent = "servo144" if i == 1 else "dagger1"
        return paths, dict(init=models / parent / "ckpt_last.pt", epochs=8, lr=1.5e-4)
    if name == "real144":
        return [real], dict(epochs=30)
    if name in ("finetune144", "mixed144"):
        paths = [real] if name == "finetune144" else [sim / "servo", real]
        return paths, dict(init=models / "dagger2/ckpt_last.pt", epochs=10, lr=8e-5)
    raise ValueError(name)


def verified(suite, name):
    paths, options = recipe(suite, name)
    folder = suite.work / "models" / name
    cfg = parameters(suite.task, paths, folder, **options)
    if not (folder / "completed.json").is_file() or not cached_training(cfg):
        raise RuntimeError(f"Expected verified {name} weights for {suite.task}")
    return folder / "ckpt_last.pt"


def fit_stage(suite, name):
    if name == "plain":
        suite.demos("plain")
        for model in ("sim96", "sim144"):
            paths, options = recipe(suite, model)
            suite.fit(model, paths, **options)
        return
    if name == "servo144":
        suite.demos("servo", dynamics=True)
    paths, options = recipe(suite, name)
    if "init" in options:
        parent = verified(suite, options["init"].parent.name)
        if name.startswith("dagger"):
            i = int(name[-1])
            suite.demos(f"rollout{i}", dynamics=True, student=parent, iteration=i)
    suite.fit(name, paths, **options)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage")
    p.add_argument("task", choices=TASKS)
    p.add_argument("work", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    if not os.environ.get("SLURM_JOB_ID") or not os.environ.get("SLURM_JOB_GPUS", os.environ.get("CUDA_VISIBLE_DEVICES")):
        raise RuntimeError("A GPU allocation is required")
    setup_env_vars(1, pick_egl_device=False)
    # Training and offline scoring use CUDA in isolated processes. During
    # closed-loop evaluation EGL owns the GPU and the small policy runs on CPU.
    run_id = os.environ.get("TRACK1_RUN_ID", PROTOCOL)
    bank = None
    if os.environ.get("TRACK1_CALIBRATED") == "1":
        if run_id == PROTOCOL:
            raise ValueError("Use a separate run ID for the calibrated comparison")
        bank = args.work / run_id / args.task / "profiles" / f"{args.task}.json"
        if not bank.is_file():
            raise FileNotFoundError(bank)
    suite = Suite(args.task, args.work, args.output, run_id, reset_bank=bank)
    stage = args.stage
    if stage in ("ik", "hybrid"):
        from cluster.console_benchmark import benchmark
        checkpoint = verified(suite, "mixed144") if stage == "hybrid" else None
        benchmark(suite, stage, checkpoint)
    elif stage.startswith("eval-"):
        name = stage.removeprefix("eval-")
        suite.benchmark(name, verified(suite, name), with_real=True)
    elif stage in ("plain", *MODELS[2:]):
        fit_stage(suite, stage)
    else:
        raise ValueError(stage)
    print("EAI_DONE", args.task, stage, flush=True)


if __name__ == "__main__":
    main()
