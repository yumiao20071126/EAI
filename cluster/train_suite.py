"""Train independent Track 1 policies without any external checkpoint."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil

import numpy as np
import torch

from learn.collect import CollectConfig, collect
from learn.common import write_json, setup_env_vars
from learn.dataset import ChunkDataset, DataConfig
from learn.evaluate import EvalConfig, evaluate
from learn.models import ModelConfig
from learn.policy import LearnedPolicy
from learn.train import TrainConfig, train_subprocess
from cluster.prepare_real import SIZE

TASKS = ("lift", "stack", "sort")
LOW = (96, 128)
# One renderer per card. Simultaneous EGL context creation from four spawned
# processes stalled on the cluster, while a single renderer completed 12 steps.
WORKERS = 1


def parameters(task, paths, dest, size=SIZE, init=None, epochs=16, lr=3e-4):
    return TrainConfig(data_dirs=tuple(map(str, paths)), out_dir=str(dest),
                       model=ModelConfig(image_size=size, chunk=10),
                       data=DataConfig(image_size=size, aux_keys=(), decode_threads=4),
                       right_only=task != "sort", aux_weight=0., seed=17,
                       batch_size=64, epochs=epochs, max_steps=12000 if init is None else 5000,
                       lr=lr, warmup_steps=150, default_n_exec=2, num_threads=4,
                       init_ckpt=str(init) if init else None, keep_stats=True,
                       device="cuda:0", require_cuda=True, gpu_mem_cap_mb=24576)


def offline(task, checkpoint, heldout):
    """First-action error on held-out recordings, separately for joint and gripper."""
    policy = LearnedPolicy(str(checkpoint), task=task, device="cuda:0")
    data = ChunkDataset([str(heldout)], DataConfig(image_size=policy.image_size, aux_keys=()))
    errors = []
    with torch.inference_mode():
        for batch in data.iterate(np.arange(len(data)), 64, False, np.random.default_rng(17), drop_last=False):
            rgb = batch["images"].cuda().float() / 255
            state = policy.norm.norm(batch["state"].cuda(), "state")
            out = policy.model(rgb, state, batch["task"].cuda())
            pred = policy.norm.unnorm(out["action"], "act")[:, 0]
            errors.append((pred.cpu() - batch["target"][:, 0]).abs().numpy())
    diffs = np.concatenate(errors)[:, 0 if task == "sort" else 6:]
    grip = np.arange(diffs.shape[1]) % 6 == 5
    return dict(frames=len(diffs), episodes=len(data.ep_len), arm_mae_deg=float(np.rad2deg(diffs[:, ~grip]).mean()),
                jaw_mae_rad=float(diffs[:, grip].mean()))


class Suite:
    def __init__(self, task, work, output):
        self.task = task
        self.work = work / task
        self.output = output / task
        self.output.mkdir(parents=True, exist_ok=True)
        self.real = self.work / "real"
        self.seed = 32000 + TASKS.index(task) * 4000

    def demos(self, name, dynamics=False, student=None, iteration=0):
        dest = self.work / "sim" / name
        count = 400 if self.task == "sort" else 300
        config = CollectConfig(task=self.task, out_dir=str(dest),
                  seed_start=self.seed + 600 * iteration, num_episodes=count if not iteration else 150,
                  actor="mixture" if student else "dart", student_ckpt=str(student) if student else None,
                  beta=.35 if iteration == 1 else 0., student_n_exec=2, perturb="mix",
                  backend="cluster.dynamics" if dynamics else "so101sim", store_aux=False,
                  noise_std=.02, num_workers=WORKERS, image_size=SIZE, render_full_res=True)
        result = collect(config)
        if result["errors"] or result["episodes"] != config.num_episodes:
            # collect() skips complete episode files. Retry only missing seeds,
            # in new renderer processes, before rejecting a partial batch.
            result = collect(config)
        if result["errors"] or result["episodes"] != config.num_episodes:
            raise RuntimeError(f"Incomplete data collection at {dest}")
        write_json(self.output / f"{name}_collection.json", result)
        return dest

    def fit(self, name, paths, **kwargs):
        dest = self.work / "models" / name
        cfg = parameters(self.task, paths, dest, **kwargs)
        # Resume evaluation after an EGL failure without retraining a completed
        # model. Each suite has a unique, immutable per-run work directory.
        if (dest / "train_result.json").is_file() and (dest / "ckpt_last.pt").is_file():
            print("Reusing completed training", dest, flush=True)
            return dest / "ckpt_last.pt"
        trained = train_subprocess(cfg)
        if not trained["meta"]["device"].startswith("cuda") or not trained["steps"]:
            raise RuntimeError("Expected nonempty GPU training")
        checkpoint = Path(trained["ckpt"])
        archive = self.output / name
        archive.mkdir(exist_ok=True)
        for item in ("ckpt_last.pt", "ckpt_best.pt", "config.json", "log.json", "train_result.json"):
            shutil.copyfile(dest / item, archive / item)
        return checkpoint

    def benchmark(self, name, path, with_real=False):
        if with_real:
            write_json(self.output / name / "heldout.json", offline(self.task, path, self.real / "heldout"))
        for condition in ("nominal", "real_perturb", "hard_perturb"):
            result = evaluate(EvalConfig(task=self.task, policy="learned", ckpt=str(path), method=name,
                         seed_start=101000, num_episodes=50, num_workers=WORKERS, n_exec=2,
                         condition=condition, full_res=True, device="cuda:0"))
            if any(e["steps"] < 0 for e in result["per_episode"]):
                raise RuntimeError("Evaluation had infrastructure errors")
            write_json(self.output / name / f"{condition}.json", result)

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
        init = self.work / "models/dagger2/ckpt_last.pt"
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
    args = parser.parse_args()
    if not torch.cuda.is_available() or not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("This job requires a Slurm GPU allocation")
    setup_env_vars(1, pick_egl_device=False)
    print(args, torch.cuda.get_device_name(0), torch.cuda.mem_get_info(0), flush=True)
    suite = Suite(args.task, args.work, args.output)
    getattr(suite, args.stage + "_suite")()
    print("EAI_DONE", args.stage, args.task, flush=True)


if __name__ == "__main__":
    main()
