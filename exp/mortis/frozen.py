"""Stack real-only control with both convolutional encoders frozen."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
import json
import multiprocessing as mp
from unittest.mock import patch

import torch

from cluster.final_stage import recipe, verified
from cluster.train_suite import Suite
from exp.mortis.run import RESULTS, WORK
from learn.common import setup_env_vars, write_json
from learn.provenance import cached_training, digest, finish_training
from learn.train import TrainConfig, build_model_from_ckpt, load_checkpoint, train


@dataclass
class FrozenConfig(TrainConfig):
    frozen_module: str = "encoders"
    experiment_sha256: str = digest(__file__)


def fit(cfg):
    def build(*args, **kwargs):
        policy, norm = build_model_from_ckpt(*args, **kwargs)
        if policy.cfg.encoder != "conv" or len(policy.encoders) != 2:
            raise ValueError("Expected the two Stack convolutional encoders")
        policy.get_submodule(cfg.frozen_module).requires_grad_(False)
        return policy, norm

    # Scope the constructor change to this single training process.
    with patch("learn.train.build_model_from_ckpt", build):
        return train(cfg)


if __name__ == "__main__":
    setup_env_vars(1, pick_egl_device=False)
    suite = Suite("stack", WORK.parent, RESULTS, WORK.name, reset_bank=WORK / "stack/profiles/stack.json")
    reference = verified(suite, "finetune144")
    steps = json.loads(reference.with_name("completed.json").read_text())["result"]["steps"]
    paths, opts = recipe(suite, "finetune144")
    base = suite.training_config("finetune144", paths, **opts)
    name = "frozen-encoders"
    folder = suite.output / name
    cfg = FrozenConfig(**vars(replace(base, out_dir=str(folder))))
    result = cached_training(cfg)
    if result is None:
        with ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn")) as pool:
            result = pool.submit(fit, cfg).result()
    parent = load_checkpoint(cfg.init_ckpt)["raw_state_dict"]
    child = load_checkpoint(result["ckpt"])["raw_state_dict"]
    changed = [k for k in parent if not torch.equal(parent[k], child[k])]
    if not changed or any(k.startswith("encoders.") for k in changed) or result["steps"] != steps:
        raise RuntimeError("Frozen encoder or matched-budget check failed")
    write_json(folder / "verified_layers.json", dict(changed=changed, total=len(parent)))
    finish_training(cfg, result)
    suite.benchmark(name, result["ckpt"], with_real=True)
    print("Completed", name, steps, flush=True)
