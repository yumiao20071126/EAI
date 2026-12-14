"""One training run (learn.train.TrainConfig) with exp_push hooks: GPU wait/race, bf16 on CPU, phase oversampling.
python exp/exp_push/train_race.py --train.data-dirs ... --train.out-dir ... [--gpu-wait-s 600 --gpu-race-s 1200 --bf16-cpu]
"""
import dataclasses
import sys

sys.path.insert(0, "/home/qhhu/yushi/proj")
sys.path.insert(0, "/home/qhhu/yushi/proj/exp/exp_push")
from learn.train import TrainConfig
from push_dagger import train_sub


@dataclasses.dataclass
class Cfg:
    train: TrainConfig = dataclasses.field(default_factory=TrainConfig)
    oversample_window: int = 0
    oversample_factor: int = 1
    bf16_cpu: bool = False
    gpu_wait_s: float = 0.0
    gpu_race_s: float = 0.0
    gpu_only: bool = False


if __name__ == "__main__":
    import tyro
    c = tyro.cli(Cfg)
    hooks = {"oversample_window": c.oversample_window, "oversample_factor": c.oversample_factor, "bf16_cpu": c.bf16_cpu,
             "gpu_wait_s": c.gpu_wait_s, "gpu_race_s": c.gpu_race_s,
             "gpu_only": c.gpu_only}
    r = train_sub(c.train, hooks)
    print("[train_race] done", r["ckpt"], r["steps"], r["meta"].get("device"), flush=True)
