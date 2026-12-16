"""Match the calibrated Stack mixed-training budget to real-only fine-tuning."""
from dataclasses import replace
import json

from cluster.final_stage import recipe, verified
from cluster.train_suite import Suite
from exp.mortis.run import RESULTS, WORK
from learn.common import setup_env_vars
from learn.provenance import cached_training, finish_training
from learn.train import train_subprocess


if __name__ == "__main__":
    setup_env_vars(1, pick_egl_device=False)
    bank = WORK / "stack/profiles/stack.json"
    suite = Suite("stack", WORK.parent, RESULTS, WORK.name, reset_bank=bank)
    real = verified(suite, "finetune144")
    receipt = json.loads(real.with_name("completed.json").read_text())
    steps = receipt["result"]["steps"]
    paths, opts = recipe(suite, "mixed144")
    cfg = suite.training_config("mixed144", paths, **opts)
    if cfg.init_ckpt != str(verified(suite, "dagger2")) or cfg.real_loss_fraction != 0.5:
        raise ValueError("Expected calibrated DAgger parent and balanced mixing")
    name = "mixed-matched"
    cfg = replace(cfg, out_dir=str(suite.output / name), max_steps=steps)
    result = cached_training(cfg)
    if result is None:
        result = train_subprocess(cfg)
        finish_training(cfg, result)
    if result["steps"] != steps:
        raise RuntimeError("Unequal update budgets")
    suite.benchmark(name, result["ckpt"], with_real=True)
    print("Completed", name, steps, flush=True)
