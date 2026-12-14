"""Train a multi-view RGB+proprio action-chunk policy by behaviour cloning on expert-labelled data.

Example:
  python -m learn.train --data-dirs exp/foo/data/demo --out-dir exp/foo/ckpt/bc0 --epochs 20
Outputs in out_dir: ckpt_last.pt, ckpt_best.pt (lowest val loss), log.json, loss.png, config.json
"""
from __future__ import annotations

import copy
import dataclasses
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, Literal, Optional, Tuple

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import torch.nn.functional as F

from learn.common import TASKS, pick_device, write_json
from learn.dataset import AugConfig, ChunkDataset, DataConfig, Normalizer, augment_images, from_rel
from learn.models import ModelConfig, Policy, count_params


@dataclasses.dataclass
class TrainConfig:
    data_dirs: Tuple[str, ...] = ()
    out_dir: str = "ckpt"
    epochs: int = 20
    batch_size: int = 64
    lr: float = 3e-4
    min_lr_frac: float = 0.05
    weight_decay: float = 1e-4
    warmup_steps: int = 300
    grad_clip: float = 1.0
    ema: float = 0.995                       # EMA of weights (0 = off); policy uses EMA weights
    val_frac: float = 0.05                   # held-out episodes for val loss
    device: str = "auto"                     # auto | cpu | cuda | cuda:N  (auto = GPU only if enough free memory)
    require_cuda: bool = False               # fail instead of consuming a GPU allocation on CPU
    right_only: bool = False                 # no loss on the padded left arm of single-arm data
    gpu_mem_cap_mb: int = 1100
    num_threads: int = 8
    seed: int = 0
    init_ckpt: Optional[str] = None          # warm start (DAgger)
    keep_stats: bool = True                  # with init_ckpt: keep its normalization stats
    max_minutes: Optional[float] = None      # wall-clock budget (stops after the current epoch... or mid-epoch)
    max_steps: Optional[int] = None          # cap on optimizer steps
    aux_weight: float = 0.1                  # auxiliary privileged-state prediction loss weight (0 = off)
    loss: Literal["l1", "l2", "huber"] = "l1"
    pad_weight: float = 1.0                  # weight of padded (beyond episode end) chunk steps
    chunk_decay: float = 0.0                 # w_k = exp(-decay k)
    state_noise: float = 0.0                 # Gaussian noise added to normalized proprio input (train only)
    recovery_noise_rad: float = 0.0          # perturb arm angles and adjust relative labels to keep absolute goals
    real_loss_fraction: Optional[float] = None  # weight of the real-domain mean in mixed training
    log_every: int = 100
    save_every_epochs: int = 5
    # policy execution defaults written into the checkpoint
    default_n_exec: int = 2
    default_temporal_ensemble: bool = False
    data: DataConfig = dataclasses.field(default_factory=DataConfig)
    model: ModelConfig = dataclasses.field(default_factory=ModelConfig)
    aug: AugConfig = dataclasses.field(default_factory=AugConfig)
    verbose: bool = True


def _loss_fn(pred, target, kind):
    if kind == "l1":
        return (pred - target).abs()
    if kind == "l2":
        return (pred - target) ** 2
    return F.smooth_l1_loss(pred, target, reduction="none", beta=0.5)


def recovery_sample(state, relative, noise, right_only, bounds=None):
    """Jitter the input while preserving the absolute path and reachable first step."""
    if bounds is not None:
        lower, upper, step = (value.to(state) for value in bounds)
        first = relative[:, 0]
        noise = noise.clamp(min=torch.maximum(lower - state, first - step),
                            max=torch.minimum(upper - state, first + step))
    noise = noise.clone()
    noise[:, 5::6] = 0  # jaw commands are absolute
    if right_only:
        noise[:, :6] = 0
    return state + noise, relative - noise[:, None]


def action_loss(diff, weights, real, real_fraction=None):
    """Average over supervised elements, optionally mixing independent domain means."""
    numerator = (diff * weights).sum(dim=(1, 2))
    mass = weights.expand_as(diff).sum(dim=(1, 2))
    if real_fraction is None:
        return numerator.sum() / mass.sum().clamp_min(1.)
    total = torch.stack([(mass * domain).sum() for domain in (real, ~real)])
    loss = torch.stack([(numerator * domain).sum() for domain in (real, ~real)]) / total.clamp_min(1.)
    fractions = total.new_tensor([real_fraction, 1.-real_fraction]) * (total > 0)
    return (loss * fractions).sum() / fractions.sum().clamp_min(1e-8)


def load_checkpoint(path: str, map_location="cpu") -> Dict:
    # Historical normalization statistics are NumPy float32 arrays. Allow just
    # that representation, without falling back to unrestricted pickle loading.
    try:
        from numpy._core.multiarray import _reconstruct
    except ImportError:
        from numpy.core.multiarray import _reconstruct
    with torch.serialization.safe_globals([
        np.ndarray, np.dtype, type(np.dtype("float32")), _reconstruct,
        (_reconstruct, "numpy.core.multiarray._reconstruct"),
        (_reconstruct, "numpy._core.multiarray._reconstruct"),
    ]):
        return torch.load(path, map_location=map_location, weights_only=True)


def build_model_from_ckpt(ck: Dict, use_ema: bool = True) -> Tuple[Policy, Normalizer]:
    mcfg = ModelConfig(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in ck["model_cfg"].items()})
    if mcfg.encoder == "resnet18":
        mcfg = dataclasses.replace(mcfg, resnet_pretrained=False)  # weights come from the checkpoint
    model = Policy(mcfg)
    sd = ck["state_dict"] if (use_ema or "raw_state_dict" not in ck) else ck["raw_state_dict"]
    model.load_state_dict(sd)
    return model, Normalizer(ck["normalizer"])


class _EMA:
    def __init__(self, model, decay):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model, step):
        d = min(self.decay, (1 + step) / (10 + step))
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(d).add_(v.detach(), alpha=1 - d)
            else:
                self.shadow[k].copy_(v)

    def to(self, device):
        self.shadow = {k: v.to(device) for k, v in self.shadow.items()}


def train(cfg: TrainConfig) -> Dict:
    t_start = time.time()
    if not math.isfinite(cfg.recovery_noise_rad) or cfg.recovery_noise_rad < 0:
        raise ValueError("Expected nonnegative finite recovery noise")
    if cfg.real_loss_fraction is not None and not 0 < cfg.real_loss_fraction < 1:
        raise ValueError("Mixed real loss fraction must be between 0 and 1")
    torch.set_num_threads(cfg.num_threads)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if not cfg.data_dirs:
        raise ValueError("--data-dirs required")

    ds = ChunkDataset(cfg.data_dirs, dataclasses.replace(cfg.data, chunk=cfg.model.chunk), verbose=cfg.verbose)
    tasks = sorted({e["task"] for e in ds.ep_meta})
    if cfg.right_only and "sort" in tasks:
        raise ValueError("Sort requires a dual-arm model")
    tr_idx, va_idx = ds.split_episodes(cfg.val_frac, seed=cfg.seed)
    if not len(tr_idx):
        raise ValueError("No training frames left after splitting episodes")
    if cfg.real_loss_fraction is not None and (not ds.real[tr_idx].any() or ds.real[tr_idx].all()):
        raise ValueError("Mixed training needs both real and simulated training windows")
    init = load_checkpoint(cfg.init_ckpt) if cfg.init_ckpt else None
    aux_dim = ds.aux.shape[1] if cfg.aux_weight > 0 else 0
    mcfg = dataclasses.replace(cfg.model, cameras=tuple(ds.cameras), image_size=tuple(ds.image_size), aux_dim=aux_dim)
    if init is not None:
        if cfg.data.recording_bank:
            prev = init["train_cfg"]
            if (tuple(prev["data"].get("recording_bank", ())) != cfg.data.recording_bank
                    or prev["seed"] != cfg.seed or prev["val_frac"] != cfg.val_frac):
                raise ValueError("Parent and child use different validation groups")
        # architecture comes from the init checkpoint (must be compatible with the data)
        icfg = init["model_cfg"]
        mcfg = ModelConfig(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in icfg.items()})
        if tuple(mcfg.cameras) != tuple(ds.cameras):
            raise ValueError(f"init ckpt cameras {mcfg.cameras} != data cameras {ds.cameras}")
        if tuple(mcfg.image_size) != tuple(ds.image_size) or mcfg.chunk != ds.cfg.chunk:
            raise ValueError("Initialization checkpoint has incompatible resolution or horizon")
        if cfg.keep_stats and init.get("meta", {}).get("joint_targets", "original") != cfg.data.joint_targets:
            raise ValueError("Cannot reuse normalization across different target conventions")
        if init.get("meta", {}).get("task") not in (None, *tasks):
            raise ValueError("Initialization checkpoint task does not match training data")
        aux_dim = mcfg.aux_dim
        if mcfg.aux_dim and mcfg.aux_dim != ds.aux.shape[1]:
            raise ValueError(f"aux dim mismatch: ckpt {mcfg.aux_dim} vs data {ds.aux.shape[1]}")
    if init is not None and cfg.keep_stats:
        norm = Normalizer(init["normalizer"])
    else:
        norm = ds.compute_normalizer(tr_idx)
    if init is not None:
        model, _ = build_model_from_ckpt(init, use_ema=False)
    else:
        model = Policy(mcfg)
    device = pick_device(cfg.device, cfg.gpu_mem_cap_mb, verbose=cfg.verbose)
    if cfg.require_cuda and device.type != "cuda":
        raise RuntimeError("CUDA unavailable in the allocated GPU job")
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    ema = _EMA(model, cfg.ema) if cfg.ema > 0 else None
    if init is not None and ema is not None and "state_dict" in init:
        ema.shadow = {k: v.detach().clone().to(device) for k, v in init["state_dict"].items()}
    steps_per_epoch = max(1, len(tr_idx) // cfg.batch_size)
    total_steps = steps_per_epoch * cfg.epochs
    if cfg.max_steps:
        total_steps = min(total_steps, cfg.max_steps)

    def lr_at(step):
        if step < cfg.warmup_steps:
            return cfg.lr * (step + 1) / cfg.warmup_steps
        p = min(1.0, (step - cfg.warmup_steps) / max(1, total_steps - cfg.warmup_steps))
        return cfg.lr * (cfg.min_lr_frac + (1 - cfg.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * p)))

    K = mcfg.chunk
    recovery_bounds = None
    if cfg.recovery_noise_rad and cfg.data.joint_targets != "original":
        from learn.joint_space import STEP, limits
        recovery_bounds = tuple(torch.tensor(x, dtype=torch.float32, device=device) for x in (*limits(), STEP))
    kw = torch.exp(-cfg.chunk_decay * torch.arange(K, dtype=torch.float32)).view(1, K, 1)
    meta = {"task": tasks[0] if len(tasks) == 1 else None,
            "train_real_frames": int(ds.real[tr_idx].sum()), "val_real_frames": int(ds.real[va_idx].sum()),
            "real_loss_fraction": cfg.real_loss_fraction,
            "val_episode_seeds": [ds.ep_meta[i]["seed"] for i in np.unique(ds.ep_id[va_idx])],
            "unreachable_frames": int((~ds.reachable).sum()),
            "right_only": cfg.right_only, "joint_targets": cfg.data.joint_targets,
            "n_params": count_params(model), "frames": ds.num_frames, "train_frames": len(tr_idx), "val_frames": len(va_idx),
            "episodes": len(ds.ep_len), "device": str(device), "steps_per_epoch": steps_per_epoch,
            "aux_keys": ds.aux_keys if aux_dim else [], "data_dirs": list(cfg.data_dirs)}
    write_json(out / "config.json", {"train": dataclasses.asdict(cfg), "model": dataclasses.asdict(mcfg), "meta": meta})
    if cfg.verbose:
        print(f"[train] params={meta['n_params']/1e6:.2f}M train_frames={len(tr_idx)} val_frames={len(va_idx)} "
              f"steps/epoch={steps_per_epoch} total_steps={total_steps} device={device}", flush=True)

    def to_dev(b):
        return {k: v.to(device, non_blocking=True) for k, v in b.items()}

    def compute(b, train_mode: bool, mdl):
        imgs = b["images"].float().div_(255.0)
        if train_mode:
            imgs = augment_images(imgs, cfg.aug)
        observed, relative = b["state"], b["target"]
        if train_mode and cfg.recovery_noise_rad:
            noise = torch.randn_like(observed) * cfg.recovery_noise_rad
            observed, relative = recovery_sample(observed, relative, noise, cfg.right_only, recovery_bounds)
        s = norm.norm(observed, "state")
        if train_mode and cfg.state_noise > 0:
            s = s + torch.randn_like(s) * cfg.state_noise
        o = mdl(imgs, s, b["task"])
        tgt = norm.norm(relative, "act")
        w = kw.to(tgt.device) * (torch.where(b["pad"], cfg.pad_weight, 1.0) * b["valid"].float()).unsqueeze(-1)
        active = slice(6, None) if cfg.right_only else slice(None)
        diff = _loss_fn(o["action"][..., active], tgt[..., active], cfg.loss)
        l_act = action_loss(diff, w, b["real"], cfg.real_loss_fraction if train_mode else None)
        loss = l_act
        l_aux = torch.zeros((), device=tgt.device)
        if aux_dim and "aux" in o:
            l_aux = F.mse_loss(o["aux"], norm.norm(b["aux"], "aux"))
            loss = loss + cfg.aux_weight * l_aux
        with torch.no_grad():
            pred_abs = from_rel(norm.unnorm(o["action"][:, 0:1], "act"), observed)
            tgt_abs = from_rel(relative[:, 0:1], observed)
            err0 = (pred_abs[..., active] - tgt_abs[..., active]).abs().mean()
        metrics = {"loss": loss.item(), "act": l_act.item(), "aux": l_aux.item(), "err0_rad": err0.item()}
        if not train_mode:
            metrics["weight"] = w.sum().item()
        return loss, metrics

    def run_val(mdl):
        if len(va_idx) == 0:
            return {}
        mdl.eval()
        agg: Dict[str, float] = {}
        n = mass = 0
        vidx = va_idx if len(va_idx) <= 4000 else np.random.default_rng(0).choice(va_idx, 4000, replace=False)
        with torch.no_grad():
            for b in ds.iterate(vidx, 256, False, rng, drop_last=False):
                _, m = compute(to_dev(b), False, mdl)
                bs = len(b["state"])
                weight = m.pop("weight")
                mass += weight
                for k, v in m.items():
                    agg[k] = agg.get(k, 0.0) + v * (weight if k == "act" else bs)
                n += bs
        mdl.train()
        val = {k: v / (mass if k == "act" else n) for k, v in agg.items()}
        val["loss"] = val["act"] + cfg.aux_weight * val["aux"]
        return val

    eval_model = copy.deepcopy(model) if ema is not None else model
    log = {"meta": meta, "train": [], "val": []}
    best = float("inf")
    step = 0
    stop = False
    model.train()

    def ckpt_dict(epoch, val):
        sd = {k: v.detach().cpu() for k, v in (ema.shadow if ema else model.state_dict()).items()}
        raw = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        return {"model_cfg": dataclasses.asdict(mcfg), "state_dict": sd, "raw_state_dict": raw,
                "normalizer": norm.to_dict(), "train_cfg": dataclasses.asdict(cfg), "aux_keys": ds.aux_keys if aux_dim else [],
                "policy_defaults": {"n_exec": cfg.default_n_exec, "temporal_ensemble": cfg.default_temporal_ensemble},
                "tasks": list(TASKS), "epoch": epoch, "step": step, "val": val, "meta": meta}

    run = {"loss": 0.0, "n": 0}
    t_ep = time.time()
    for epoch in range(cfg.epochs):
        mixed = cfg.real_loss_fraction is not None
        order = ds.mixed_order(tr_idx, rng) if mixed else tr_idx
        for b in ds.iterate(order, cfg.batch_size, not mixed, rng):
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            try:
                loss, m = compute(to_dev(b), True, model)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip, error_if_nonfinite=True)
                opt.step()
            except torch.cuda.OutOfMemoryError:
                if cfg.require_cuda:
                    raise
                print("[train] CUDA OOM -> falling back to CPU", flush=True)
                device = torch.device("cpu")
                torch.cuda.empty_cache()
                model.to(device)
                eval_model.to(device)
                if ema:
                    ema.to(device)
                opt = torch.optim.AdamW(model.parameters(), lr=lr_at(step), weight_decay=cfg.weight_decay)
                continue
            if ema:
                ema.update(model, step)
            step += 1
            run["loss"] += m["loss"]
            run["n"] += 1
            if step % cfg.log_every == 0:
                rec = {"step": step, "epoch": epoch, "lr": lr_at(step), "loss": run["loss"] / run["n"], "act": m["act"],
                       "aux": m["aux"], "err0_rad": m["err0_rad"], "grad_norm": float(gn), "time": time.time() - t_start}
                log["train"].append(rec)
                if cfg.verbose:
                    print(f"[train] ep {epoch} step {step}/{total_steps} loss {rec['loss']:.4f} act {m['act']:.4f} "
                          f"aux {m['aux']:.4f} err0 {m['err0_rad']:.4f}rad lr {rec['lr']:.2e} "
                          f"({(time.time() - t_ep) / max(1, step - epoch * steps_per_epoch):.3f}s/it)", flush=True)
                run = {"loss": 0.0, "n": 0}
            if (cfg.max_steps and step >= cfg.max_steps) or \
                    (cfg.max_minutes and (time.time() - t_start) / 60 > cfg.max_minutes):
                stop = True
                break
        if ema:
            eval_model.load_state_dict(ema.shadow)
        val = run_val(eval_model)
        val.update(epoch=epoch, step=step, time=time.time() - t_start, epoch_time=time.time() - t_ep)
        log["val"].append(val)
        if cfg.verbose:
            print(f"[train] === epoch {epoch} val {json.dumps({k: round(v, 5) for k, v in val.items()})}", flush=True)
        ck = ckpt_dict(epoch, val)
        torch.save(ck, out / "ckpt_last.pt")
        vl = val.get("act", -epoch)
        if vl < best:
            best = vl
            torch.save(ck, out / "ckpt_best.pt")
        if cfg.save_every_epochs and (epoch + 1) % cfg.save_every_epochs == 0 and epoch + 1 < cfg.epochs:
            pass  # keep disk small: only last/best are stored
        write_json(out / "log.json", log)
        _plot(log, out / "loss.png")
        t_ep = time.time()
        if stop:
            break
    if not (out / "ckpt_best.pt").exists():
        torch.save(ckpt_dict(epoch, {}), out / "ckpt_best.pt")
    log["meta"]["train_time_s"] = time.time() - t_start
    log["meta"]["total_steps"] = step
    write_json(out / "log.json", log)
    _plot(log, out / "loss.png")
    if cfg.verbose:
        print(f"[train] done in {(time.time() - t_start) / 60:.1f} min, {step} steps -> {out}", flush=True)
    return {"ckpt": str(out / "ckpt_last.pt"), "best_ckpt": str(out / "ckpt_best.pt"), "train_time_s": time.time() - t_start,
            "steps": step, "final_val": log["val"][-1] if log["val"] else {}, "meta": meta}


def _train_entry(cfg: "TrainConfig", out_json: str):
    res = train(cfg)
    write_json(out_json, res)


def train_subprocess(cfg: TrainConfig) -> Dict:
    """Run train(cfg) in a fresh spawned process, so CUDA memory/context is released when it finishes
    (important on the shared GPUs: a lingering context blocks EGL renderers and other users)."""
    import multiprocessing as mp
    out_json = Path(cfg.out_dir) / "train_result.json"
    Path(cfg.out_dir).mkdir(parents=True, exist_ok=True)
    if out_json.exists():
        out_json.unlink()
    p = mp.get_context("spawn").Process(target=_train_entry, args=(cfg, str(out_json)))
    p.start()
    p.join()
    if p.exitcode != 0 or not out_json.exists():
        raise RuntimeError(f"training subprocess failed (exit code {p.exitcode}); see its output above")
    return json.load(open(out_json))


def _plot(log, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
        if log["train"]:
            s = [r["step"] for r in log["train"]]
            ax[0].plot(s, [r["loss"] for r in log["train"]], label="train loss")
            ax[1].plot(s, [r["err0_rad"] for r in log["train"]], label="train |a0 err| (rad)")
        if log["val"]:
            s = [r["step"] for r in log["val"] if "act" in r]
            ax[0].plot(s, [r["loss"] for r in log["val"] if "act" in r], "o-", label="val loss")
            ax[1].plot(s, [r["err0_rad"] for r in log["val"] if "act" in r], "o-", label="val |a0 err| (rad)")
        for a in ax:
            a.set_xlabel("step")
            a.legend()
            a.grid(alpha=0.3)
        ax[0].set_yscale("log")
        ax[1].set_yscale("log")
        fig.tight_layout()
        fig.savefig(path, dpi=80)
        plt.close(fig)
    except Exception as e:  # pragma: no cover
        print(f"[train] plot failed: {e}")


if __name__ == "__main__":
    import tyro
    train(tyro.cli(TrainConfig))
