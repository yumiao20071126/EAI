"""End-to-end pipeline test on the mock env:  python -m learn.tests.test_mock [workdir]"""
import dataclasses
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np


def main(work=None):
    work = Path(work or tempfile.mkdtemp(prefix="learn_mock_"))
    if work.exists():
        shutil.rmtree(work)
    from learn.collect import CollectConfig, collect
    from learn.dagger import DaggerConfig, run_dagger
    from learn.dataset import ChunkDataset, DataConfig, augment_images, AugConfig
    from learn.evaluate import EvalConfig, evaluate
    from learn.policy import LearnedPolicy
    from learn.train import TrainConfig, train
    from learn.models import ModelConfig
    import torch

    t = time.time()
    s = collect(CollectConfig(task="lift", out_dir=str(work / "demo"), num_episodes=16, actor="dart", backend="mock",
                              num_workers=4, perturb="mix"))
    assert s["episodes"] == 16, s
    print("collect ok", time.time() - t)
    ds = ChunkDataset([str(work / "demo")], DataConfig(chunk=10))
    b = ds.get_batch(np.arange(8))
    assert b["images"].shape == (8, 2, 3, 96, 128) and b["target"].shape == (8, 10, 12), {k: v.shape for k, v in b.items()}
    x = augment_images(b["images"].float() / 255, AugConfig())
    assert x.shape == b["images"].shape and float(x.min()) >= 0 and float(x.max()) <= 1
    tr = train(TrainConfig(data_dirs=(str(work / "demo"),), out_dir=str(work / "ckpt0"), epochs=2, batch_size=32,
                           device="cpu", log_every=10, warmup_steps=10,
                           model=ModelConfig(channels=(16, 16, 32, 32), hidden=128, n_layers=2)))
    pol = LearnedPolicy(tr["ckpt"])
    obs = {"images": {"front": np.zeros((480, 640, 3), np.uint8), "right_wrist": np.zeros((480, 640, 3), np.uint8)},
           "state": {"left_arm": np.zeros(6, np.float32), "right_arm": np.zeros(6, np.float32)}, "prompt": "lift the cube"}
    a = pol.get_action(obs)
    assert a.shape == (pol.n_exec, 12) and a.dtype == np.float32, a.shape
    pol2 = LearnedPolicy(tr["ckpt"], temporal_ensemble=True)
    for _ in range(3):
        assert pol2.get_action(obs).shape == (1, 12)
    r = evaluate(EvalConfig(policy="learned", ckpt=tr["ckpt"], task="lift", backend="mock", num_episodes=4, num_workers=2,
                            out_json=str(work / "eval.json"), video_dir=str(work / "vid"), num_videos=1))
    assert r["episodes"] == 4
    r = evaluate(EvalConfig(policy="expert", task="lift", backend="mock", num_episodes=4, num_workers=2,
                            out_json=str(work / "eval_expert.json")))
    print("expert success (mock)", r["success_rate"])
    cfg = DaggerConfig(task="lift", out_dir=str(work / "dagger"), backend="mock", num_workers=4, n_demos=12,
                       iterations=1, rollouts_per_iter=8, val_episodes=4, val_conditions=("nominal",),
                       train=TrainConfig(epochs=1, batch_size=32, device="cpu", log_every=10, warmup_steps=10,
                                         model=ModelConfig(channels=(16, 16, 32, 32), hidden=128, n_layers=2)),
                       epochs_per_iter=1)
    log = run_dagger(cfg)
    assert len(log) == 2, log
    print("ALL OK", time.time() - t, "s; workdir", work)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
