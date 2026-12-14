"""Load learn/ checkpoints whose encoder is the ImageNet-pretrained ResNet18 (frozen BatchNorm).

Work-around for a learn/ bug (learn.train.build_model_from_ckpt sets resnet_pretrained=False, which makes
ResNetEncoder convert BatchNorm->GroupNorm, so the saved BatchNorm state no longer loads: "Unexpected key(s) ...
running_mean"). Here the encoder is built exactly as in training (pretrained=True -> BatchNorm kept and frozen; the
ImageNet weights come from the local torch cache and are then overwritten by the checkpoint).

Use with learn.evaluate:  --policy exp.exp_sort.resnet_policy:make_policy --policy-kwargs '{"ckpt": "<path>"}'
                          --env-image-size 96 128   (IMPORTANT: same native 96x128 rendering as in training)
"""
from __future__ import annotations

import sys

sys.path.insert(0, "/home/qhhu/yushi/proj")


def _patched_build(ck, use_ema=True):
    from learn.dataset import Normalizer
    from learn.models import ModelConfig, Policy
    mcfg = ModelConfig(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in ck["model_cfg"].items()})
    model = Policy(mcfg)              # keeps resnet_pretrained as saved (True) -> BatchNorm, frozen
    sd = ck["state_dict"] if (use_ema or "raw_state_dict" not in ck) else ck["raw_state_dict"]
    model.load_state_dict(sd)
    return model, Normalizer(ck["normalizer"])


def patch():
    import learn.train as T
    T.build_model_from_ckpt = _patched_build


def make_policy(task="sort", ckpt=None, n_exec=None, **kw):
    patch()
    from learn.policy import LearnedPolicy
    return LearnedPolicy(ckpt, device="cpu", n_exec=n_exec, num_threads=1, task=task)
