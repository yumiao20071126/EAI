"""Isolated continuation of the original Sort protocol, without editing its artifacts."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil

from cluster.final_stage import recipe
from cluster.train_suite import Suite
from learn.common import setup_env_vars, write_json
from learn.joint_space import PROTOCOL, STEP, limits
from learn.provenance import code_id, digest, guard
import numpy as np

BASE = "2e7612638e443baf1e6afdd354592807c40dbd75"
SEEDS = (40645, 40732, 40738)


def verified_inputs(source):
    """Read historical evidence without touching old guards or marking a cache complete."""
    if (source / "REVISION").read_text().strip() != BASE:
        raise ValueError("Expected the first-round source snapshot")
    old = source / "work" / PROTOCOL / "sort"
    model = old / "models/servo144"
    done = json.loads((model / "completed.json").read_text())
    if done["recipe"] != digest(model / "recipe.json"):
        raise ValueError("Invalid original training record")
    cfg = json.loads((model / "recipe.json").read_text())
    parent = model / "ckpt_last.pt"
    sha = digest(parent)
    rollout = json.loads((old / "sim/rollout1/recipe.json").read_text())
    if (done["files"]["ckpt_last.pt"] != sha or rollout["student_sha256"] != sha
            or cfg["code"] != rollout["code"] or rollout["config"]["task"] != "sort"
            or cfg["config"]["data"]["joint_targets"] != "motion"):
        raise ValueError("Wrong Sort parent or recipe")
    # Same path + content hashing as training_key in the frozen first round.
    servo = old / "sim/servo"
    files = sorted(servo.glob("ep_*.npz"))
    if len(files) != 400:
        raise ValueError("Incomplete source simulations")
    h = hashlib.sha256()
    for f in files:
        h.update(str(f).encode())
        h.update(digest(f).encode())
    if h.hexdigest() != cfg["episodes_sha256"]:
        raise ValueError("Original servo training data changed")
    real = old / "real"
    for split, n in (("train", 77), ("heldout", 20)):
        if len(list((real / split).glob("ep_*.npz"))) != n:
            raise ValueError(f"Incomplete real split {split}")
    return parent, servo, real, dict(base=BASE, original_code=cfg["code"], parent_sha256=sha,
                                   original_servo_sha256=h.hexdigest(), source=str(source))


def verify_rollout(folder):
    """All 150 seeds must be present, regardless of whether the policy succeeded."""
    lo, hi = limits()
    report = {}
    for seed in range(40600, 40750):
        with np.load(folder / f"ep_{seed:06d}.npz", allow_pickle=False) as ep:
            a = ep["action"]
            if (int(ep["seed"]) != seed or str(ep["task"]) != "sort" or not len(a)
                    or a.shape != (int(ep["steps"]), 12) or not np.isfinite(a).all()
                    or np.any((a < lo - 1e-6) | (a > hi + 1e-6))
                    or np.any(np.abs(np.diff(np.vstack([ep["state"][0], a]), axis=0)) > STEP + 1e-6)):
                raise ValueError(f"Invalid recovered rollout {seed}")
            if seed in SEEDS:
                report[str(seed)] = dict(steps=len(a), success=bool(ep["success"]),
                                         arm_contact=bool(ep["arm_contact"]))
    return report


def original_dagger(suite, source):
    if suite.work.resolve().is_relative_to(source.resolve()):
        raise ValueError("Recovery requires a separate working directory")
    parent, servo, real, evidence = verified_inputs(source)
    evidence["repair_code"] = code_id()
    guard(suite.work / "source_check", evidence)
    # The two inputs are only ever read by the dataset loader. All training
    # outputs, collection buffers and evaluation writes use the new directory.
    for path, original in ((suite.real, real), (suite.work / "sim/servo", servo)):
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.is_symlink() or path.resolve() != original.resolve():
            path.symlink_to(original, target_is_directory=True)
    local = suite.work / "models/servo144/ckpt_last.pt"
    local.parent.mkdir(parents=True, exist_ok=True)
    if not local.exists():
        shutil.copyfile(parent, local)
    if digest(local) != evidence["parent_sha256"]:
        raise ValueError("Sort reference weights changed")
    write_json(suite.output / "recovery.json", evidence)
    paths, args = recipe(suite, "dagger1")
    if local != args["init"]:
        raise ValueError("Wrong first-round initialization path")
    # Every teacher intervention can change subsequent observations. Regenerate
    # all paired seeds instead of mixing 147 old trajectories with 3 new ones.
    folder = suite.demos("rollout1", dynamics=True, student=local, iteration=1)
    checks = verify_rollout(folder)
    write_json(suite.output / "retested_seeds.json", checks)
    print("SORT_REGRESSION", checks, flush=True)
    suite.fit("dagger1", paths, **args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("repair-dagger1", "repair-ik"))
    parser.add_argument("task", choices=("sort",))
    parser.add_argument("work", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    source = Path(os.environ["TRACK1_ORIGINAL"]).resolve()
    if not os.environ.get("SLURM_JOB_ID") or not os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise RuntimeError("Use a Slurm GPU allocation")
    if (Path.cwd() / "BASE_REVISION").read_text().strip() != BASE or Path.cwd().is_relative_to(source):
        raise ValueError("Run from a separate first-round recovery snapshot")
    setup_env_vars(1, pick_egl_device=False)
    suite = Suite(args.task, args.work, args.output, os.environ["TRACK1_RUN_ID"])
    if args.stage == "repair-ik":
        from cluster.console_benchmark import benchmark
        benchmark(suite, "ik", conditions=("real",))
    else:
        original_dagger(suite, source)
    print("EAI_DONE", args.task, args.stage, flush=True)


if __name__ == "__main__":
    main()
