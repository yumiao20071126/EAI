"""Train independent Track 1 policies without any external checkpoint."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import multiprocessing as mp
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import numpy as np
import torch

from learn.collect import CollectConfig, collect
from learn.common import write_json, setup_env_vars
from learn.dataset import ChunkDataset, DataConfig
from learn.provenance import cached_training, collection_key, finish_training, guard
from learn.joint_space import PROTOCOL, UnreachableReset, corrected_episode, reachable_targets
from cluster.rollout import CONDITIONS
from learn.models import ModelConfig
from learn.policy import LearnedPolicy
from learn.train import TrainConfig, train_subprocess
from cluster.prepare_real import SIZE

TASKS = ("lift", "stack", "sort")
LOW = (96, 128)
# One renderer per card. Simultaneous EGL context creation from four spawned
# processes stalled on the cluster, while a single renderer completed 12 steps.
WORKERS = 1


def parameters(task, paths, dest, size=SIZE, init=None, epochs=16, lr=3e-4,
               joint_targets="motion", recovery_noise_rad=0.01):
    """The course training entry point explicitly opts into the repaired convention."""
    if task not in TASKS or joint_targets not in ("bounded", "motion"):
        raise ValueError("The training suite requires a valid task and a constrained target mode")
    return TrainConfig(data_dirs=tuple(map(str, paths)), out_dir=str(dest),
                       model=ModelConfig(image_size=size, chunk=10),
                       data=DataConfig(image_size=size, aux_keys=(), decode_threads=4, joint_targets=joint_targets),
                       recovery_noise_rad=recovery_noise_rad,
                       right_only=task != "sort", aux_weight=0., seed=17,
                       batch_size=64, epochs=epochs, max_steps=12000 if init is None else 5000,
                       lr=lr, warmup_steps=150, default_n_exec=2, num_threads=4,
                       init_ckpt=str(init) if init else None, keep_stats=True,
                       device="cuda:0", require_cuda=True, gpu_mem_cap_mb=24576)


def _errors(difference, task):
    if not len(difference):
        return dict(arm_mae_deg=None, jaw_mae_rad=None)
    diff = np.abs(difference[:, 0 if task == "sort" else 6:])
    grip = np.arange(diff.shape[1]) % 6 == 5
    return dict(arm_mae_deg=float(np.rad2deg(diff[:, ~grip]).mean()),
                jaw_mae_rad=float(diff[:, grip].mean()))


def offline(task, checkpoint, heldout, *, device="cuda:0"):
    """Teacher-forced observations, but the same emitted chunks as closed-loop inference."""
    policy = LearnedPolicy(str(checkpoint), task=task, device=device, num_threads=1)
    data = ChunkDataset([str(heldout)], DataConfig(image_size=policy.image_size, aux_keys=(), decode_threads=1))
    if policy.cameras != data.cameras or policy.meta.get("task") not in (None, task):
        raise ValueError("Mismatched held-out cameras or checkpoint task")
    predictions, labels, originals, masks, rejected = [], [], [], [], []
    for start, length, meta in zip(data.ep_start, data.ep_len, data.ep_meta):
        if meta["task"] != task or meta["actor"] != "real":
            raise ValueError("Expected real held-out data for the requested task")
        policy.reset()
        # The limiter needs the raw measured anchor. Only target construction
        # and the network's own input transform may project it.
        states, commands = (a[start:start + length] for a in (data.states, data.actions))
        targets, valid = commands, np.ones(length, dtype=bool)
        if policy.corrected:
            projected, targets = corrected_episode(states, commands, task,
                                                    use_motion=policy.joint_targets == "motion", bounds=policy.bounds)
            valid = reachable_targets(projected, targets)
        chunks = []
        t = 0
        while t < length:
            images = data.load_images(np.array([start + t]))[0]
            obs = {"images": dict(zip(data.cameras, images)),
                   "state": {"left_arm": states[t, :6], "right_arm": states[t, 6:]}, "prompt": task}
            try:
                actions = np.asarray(policy.get_action(obs))[:length - t]
            except UnreachableReset as error:
                if t or not policy.corrected:
                    raise
                # Never fabricate a valid start or silently restart mid-episode.
                rejected.append(dict(episode=int(meta["seed"]), frames=int(length), joints=error.indices))
                break
            if actions.ndim != 2 or actions.shape[1] != 12 or not len(actions) or not np.isfinite(actions).all():
                raise ValueError("Invalid emitted policy chunk")
            chunks.append(actions)
            t += len(actions)
        else:
            predictions.append(np.concatenate(chunks))
            labels.append(targets)
            originals.append(commands)
            masks.append(valid)
    pred, ref, raw = (np.concatenate(v) if v else np.empty((0, 12)) for v in (predictions, labels, originals))
    valid = np.concatenate(masks) if masks else np.zeros(0, dtype=bool)
    return dict(protocol="raw measured observations, complete episodes, training mask",
                joint_targets=policy.joint_targets, total_episodes=len(data.ep_meta), episodes=len(labels),
                total_frames=len(data.states), emitted_frames=len(pred), frames=int(valid.sum()),
                masked_frames=int((~valid).sum()), rejected_resets=rejected,
                rejected_frames=sum(r["frames"] for r in rejected),
                **_errors((pred - ref)[valid], task),
                vs_original_commands=_errors((pred - raw)[valid], task),
                all_emitted_vs_original=_errors(pred - raw, task))


class Suite:
    def __init__(self, task, work, output, run_id=PROTOCOL, *, reset_bank=None):
        if not run_id or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", run_id):
            raise ValueError("Expected a single run directory name")
        if task not in TASKS:
            raise ValueError("Unknown task")
        self.task = task
        self.work = work / run_id / task
        self.output = output / run_id / task
        self.output.mkdir(parents=True, exist_ok=True)
        self.real = self.work / "real"
        self.reset_bank = reset_bank
        self.seed = 32000 + TASKS.index(task) * 4000

    def demos(self, name, dynamics=False, student=None, iteration=0, *, sample_count=None):
        dest = self.work / "sim" / name
        count = 400 if self.task == "sort" else 300
        calibrated = dynamics and self.reset_bank is not None
        total = sample_count if sample_count is not None else (150 if iteration else count)
        if total < 1:
            raise ValueError("Expected at least one episode")
        config = CollectConfig(task=self.task, out_dir=str(dest),
                  seed_start=self.seed + 600 * iteration, num_episodes=total,
                  actor="mixture" if student else "dart", student_ckpt=str(student) if student else None,
                  beta=.35 if iteration == 1 else 0., student_n_exec=2, perturb="mix",
                  backend="cluster.calibrated" if calibrated else "cluster.dynamics" if dynamics else "so101sim",
                  reset_bank=str(self.reset_bank) if calibrated else None,
                  expert_variant="handover" if calibrated and self.task == "sort" else "v1", store_aux=False,
                  noise_std=.02, num_workers=WORKERS, image_size=SIZE, render_full_res=True)
        guard(dest, collection_key(config))
        result = collect(config)
        if result["errors"] or result["episodes"] != config.num_episodes:
            # collect() skips complete episode files. Retry only missing seeds,
            # before rejecting a partial batch.
            result = collect(config)
        if result["errors"] or result["episodes"] != config.num_episodes:
            raise RuntimeError(f"Incomplete data collection at {dest}")
        if calibrated:
            from cluster.quality import audit
            result["quality"] = audit(config)
        write_json(self.output / f"{name}_collection.json", result)
        return dest

    def training_config(self, name, paths, **kwargs):
        """One recipe for fitting, cache checks, downstream transfer and evaluation."""
        cfg = parameters(self.task, paths, self.work / "models" / name, **kwargs)
        if self.reset_bank is None:
            return cfg
        from cluster.calibrated import load_bank
        bank = tuple(sorted(row["episode"] for row in load_bank(self.reset_bank, self.task)))
        data = replace(cfg.data, recording_bank=bank, exclude_padding=True, executed_anchors=True)
        return replace(cfg, data=data, pad_weight=0.,
                       real_loss_fraction=.5 if name == "mixed144" else None)

    def fit(self, name, paths, **kwargs):
        cfg = self.training_config(name, paths, **kwargs)
        dest = Path(cfg.out_dir)
        trained = cached_training(cfg)
        if trained is None:
            trained = train_subprocess(cfg)
            finish_training(cfg, trained)
        else:
            print("Verified cached training", dest, flush=True)
        checkpoint = dest / "ckpt_last.pt"
        archive = self.output / name
        archive.mkdir(exist_ok=True)
        for item in ("ckpt_last.pt", "ckpt_best.pt", "config.json", "log.json", "recipe.json", "completed.json"):
            shutil.copyfile(dest / item, archive / item)
        write_json(archive / "train_result.json", trained)
        return checkpoint

    def benchmark(self, name, path, with_real=False):
        if with_real:
            # Finish CUDA inference and release its context before opening EGL.
            with ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn")) as pool:
                score = pool.submit(offline, self.task, path, self.real / "heldout").result()
            write_json(self.output / name / "heldout.json", score)
        # One fresh GL process per condition. A failed process retries only
        # missing seeds; errors and watchdog exits never become task failures.
        for condition in CONDITIONS:
            command = [sys.executable, "-m", "cluster.rollout", self.task, str(path), str(self.output / name),
                       "--method", name, "--conditions", condition, "--cpu-policy"]
            for attempt in range(2):
                try:
                    result = subprocess.run(command, timeout=5400)
                except subprocess.TimeoutExpired:
                    print(f"Timeout in {name}/{condition} attempt {attempt+1}", flush=True)
                    continue
                if result.returncode == 0:
                    break
            else:
                raise RuntimeError(f"Evaluation failed twice: {name} {condition}")

    def sim_suite(self):
        plain = self.demos("plain")
        small = self.fit("sim96", [plain], size=LOW)
        large = self.fit("sim144", [plain])
        domain = self.demos("servo", dynamics=True)
        robust = self.fit("servo144", [domain])
        paths = [domain]
        current = robust
        for i in (1, 2):
            paths.append(self.demos(f"rollout{i}", dynamics=True, student=current, iteration=i))
            current = self.fit(f"dagger{i}", paths, init=current, epochs=8, lr=1.5e-4)
        for name, path in [("sim96", small), ("sim144", large), ("servo144", robust), ("dagger2", current)]:
            self.benchmark(name, path)

    def real_suite(self):
        real = self.fit("real144", [self.real / "train"], epochs=30)
        self.benchmark("real144", real, with_real=True)

    def mixed_suite(self):
        sim = self.work / "sim"
        parent = self.work / "models/dagger2"
        prev = self.work / "models/dagger1/ckpt_last.pt"
        parent_cfg = self.training_config("dagger2", [sim / "servo", sim / "rollout1", sim / "rollout2"],
                                          init=prev, epochs=8, lr=1.5e-4)
        if not (parent / "completed.json").is_file() or not cached_training(parent_cfg):
            raise ValueError("Missing verified DAgger parent from the same run")
        init = parent / "ckpt_last.pt"
        # Use new sim samples + actual commands. This is a fresh internal
        # checkpoint, not a dependency on the team's missing midterm weights.
        mixed = self.fit("mixed144", [sim / "servo", self.real / "train"],
                         init=init, epochs=10, lr=8e-5)
        write_json(self.output / "dagger2" / "heldout.json", offline(self.task, init, self.real / "heldout"))
        self.benchmark("mixed144", mixed, with_real=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["sim", "real", "mixed"])
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("work", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--run-id", default=os.environ.get("TRACK1_RUN_ID", PROTOCOL))
    args = parser.parse_args()
    if not torch.cuda.is_available() or not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("This job requires a Slurm GPU allocation")
    setup_env_vars(1, pick_egl_device=False)
    print(args, torch.cuda.get_device_name(0), torch.cuda.mem_get_info(0), flush=True)
    suite = Suite(args.task, args.work, args.output, args.run_id)
    getattr(suite, args.stage + "_suite")()
    print("EAI_DONE", args.stage, args.task, flush=True)


if __name__ == "__main__":
    main()
