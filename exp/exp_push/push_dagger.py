"""exp_push DAgger driver = learn.dagger + per-iteration schedules + optional training hooks (no edits to learn/).

Same data/ckpt layout as learn.dagger (data/iter<i>, ckpt/iter<i>/ckpt_last.pt, dagger_log.json), resumable.
Extra options:
  --betas 0.5 0 0 ...         beta for DAgger iterations 1..M (overrides beta0/beta_decay); 0 -> pure student rollouts
  --rollouts 200 300 ...      rollouts per iteration 1..M (last value repeats)
  --iter-steps 6000 ...       optimizer-step cap per iteration 1..M (last value repeats)
  --oversample-window W --oversample-factor F
                              frames t in [t_s - W, t_s + W//3] around every gripper-label switch t_s get F copies
                              in the training index (grasp / release phases)
  --bf16-cpu                  bf16 autocast for training forward passes when training on CPU
  --init-ckpt-iter0 PATH      skip BC from scratch: iteration 0 = warm start from PATH on iter-0 data
  --extra-data-dirs ...       additional (own-seed) data dirs aggregated into every training
Training runs in a spawned subprocess (CUDA context released before collection/eval) with the hooks applied there.
"""
from __future__ import annotations

import dataclasses
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, "/home/qhhu/yushi/proj")
import numpy as np

from learn.collect import CollectConfig, collect
from learn.common import dir_size_mb, write_json
from learn.dagger import DaggerConfig
from learn.evaluate import EvalConfig, evaluate


@dataclasses.dataclass
class PushConfig:
    dagger: DaggerConfig = dataclasses.field(default_factory=DaggerConfig)
    betas: Optional[Tuple[float, ...]] = None
    rollouts: Optional[Tuple[int, ...]] = None
    iter_steps: Optional[Tuple[int, ...]] = None
    oversample_window: int = 0
    oversample_factor: int = 1
    bf16_cpu: bool = False
    gpu_wait_s: float = 0.0           # before each training: wait up to this long for a GPU with >= 1.75 GB free
    gpu_race_s: float = 0.0           # if training started on CPU and a GPU frees up within this many s: restart on GPU
    gpu_only: bool = False            # never train on CPU: wait (up to gpu_wait_s per attempt) for a free GPU
    init_ckpt_iter0: Optional[str] = None
    extra_data_dirs: Tuple[str, ...] = ()
    method_prefix: str = "push"
    seed_stride: int = 1000           # DAgger iteration i collects seeds dagger_seed_base + seed_stride * i + [0, n)


def _pick(seq, i, default):
    if not seq:
        return default
    return seq[min(i - 1, len(seq) - 1)]


# ----------------------------------------------------------------------------- training hooks (run in the subprocess)
def _apply_hooks(hooks: Dict):
    import torch
    from learn import dataset as D
    from learn import models as M
    if hooks.get("oversample_factor", 1) > 1 and hooks.get("oversample_window", 0) > 0:
        W, F = int(hooks["oversample_window"]), int(hooks["oversample_factor"])
        orig_split = D.ChunkDataset.split_episodes

        def split(self, val_frac=0.05, seed=0, min_val=1):
            tr, va = orig_split(self, val_frac, seed, min_val)
            crit = np.zeros(self.num_frames, bool)
            for s, n in zip(self.ep_start, self.ep_len):
                for gi in (5, 11):
                    closed = self.actions[s:s + n, gi] < 0.3
                    sw = np.nonzero(closed[1:] != closed[:-1])[0] + 1
                    for t in sw[sw >= 10]:  # ignore the initial open command at reset
                        crit[s + max(0, t - W): s + min(n, t + W // 3 + 1)] = True
            extra = tr[crit[tr]]
            print(f"[push] oversampling {len(extra)} / {len(tr)} train frames x{F} (window {W})", flush=True)
            return np.concatenate([tr] + [extra] * (F - 1)), va

        D.ChunkDataset.split_episodes = split
    if hooks.get("bf16_cpu"):
        orig_fwd = M.Policy.forward

        def fwd(self, images, state, task=None):
            if self.training and images.device.type == "cpu":
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    out = orig_fwd(self, images, state, task)
                return {k: v.float() for k, v in out.items()}
            return orig_fwd(self, images, state, task)

        M.Policy.forward = fwd


def _train_entry(tcfg, hooks: Dict, out_json: str):
    _apply_hooks(hooks)
    if tcfg.device == "auto":
        # decide the device BEFORE loading the dataset (same 'auto' rule as learn.common.pick_device: GPU only if
        # >= 1700 MB free, allocator capped) so that a free GPU is not lost during the ~20 s of data loading
        import fcntl
        import torch
        from learn.common import pick_device
        torch.set_num_threads(tcfg.num_threads)
        # serialize device picks among exp_push processes (otherwise several of them see the same free memory)
        with open("/home/qhhu/yushi/proj/exp/exp_push/.gpu_pick.lock", "w") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            dev = pick_device("auto", tcfg.gpu_mem_cap_mb)
            # (no extra reservation: the CUDA context created by pick_device already claims ~0.5 GB; a 560 MB
            #  torch.empty under the 700 MB allocator cap raised OOM)
            fcntl.flock(lk, fcntl.LOCK_UN)
        if dev.type != "cuda" and hooks.get("gpu_only"):
            print("[push] gpu_only: no GPU at pick time -> exit 3 (driver will wait and retry)", flush=True)
            sys.exit(3)
        tcfg = dataclasses.replace(tcfg, device=str(dev))
    from learn.train import train
    res = train(tcfg)
    write_json(out_json, res)


def _wait_for_gpu(max_wait_s: float, need_mb: int = 1750) -> bool:
    """Poll nvidia-smi until some GPU has >= need_mb free (the learn.common.pick_device 'auto' threshold is 1700)."""
    from learn.common import gpu_free_mb
    t0 = time.time()
    while True:
        free = gpu_free_mb()
        if free and max(free.values()) >= need_mb:
            return True
        if time.time() - t0 >= max_wait_s:
            print(f"[push] no GPU with >= {need_mb} MB free after {max_wait_s:.0f}s ({free}) -> CPU", flush=True)
            return False
        time.sleep(10)


def train_sub(tcfg, hooks: Dict) -> Dict:
    """Run one training in a spawned subprocess. device 'auto': optional wait for a free GPU; if the run starts on CPU
    and a GPU frees up within gpu_race_s, restart it on the GPU (<= 4 restarts). Exit code 3 from the child means
    'GPU pick failed' -> gpu_only: wait for a GPU and retry; otherwise retry immediately (it will pick the CPU)."""
    out_json = Path(tcfg.out_dir) / "train_result.json"
    Path(tcfg.out_dir).mkdir(parents=True, exist_ok=True)
    if out_json.exists():
        out_json.unlink()
    auto = tcfg.device == "auto"
    if auto and hooks.get("gpu_wait_s", 0) > 0:
        _wait_for_gpu(hooks["gpu_wait_s"])
    cfg_json = Path(tcfg.out_dir) / "config.json"
    ctx = mp.get_context("spawn")

    def spawn():
        cfg_json.unlink(missing_ok=True)
        q = ctx.Process(target=_train_entry, args=(tcfg, hooks, str(out_json)))
        q.start()
        return q

    p = spawn()
    t_start = time.time()
    race_s = float(hooks.get("gpu_race_s", 0)) if auto else 0.0
    n_restarts, n_retry = 0, 0
    while True:
        p.join(10)
        if not p.is_alive():
            if p.exitcode == 3 and n_retry < 50:
                n_retry += 1
                if hooks.get("gpu_only"):
                    if not _wait_for_gpu(hooks.get("gpu_wait_s", 3600)):
                        raise RuntimeError("gpu_only: no GPU became available in time")
                p = spawn()
                continue
            break
        if race_s <= 0 or time.time() - t_start > race_s or n_restarts >= 4:
            continue
        try:
            dev = json.load(open(cfg_json))["meta"]["device"] if cfg_json.exists() else None
        except Exception:
            dev = None
        if dev != "cpu":
            continue
        from learn.common import gpu_free_mb
        free = gpu_free_mb()
        if free and max(free.values()) >= hooks.get("race_need_mb", 2600):
            print(f"[push] GPU became free ({free}) after {time.time() - t_start:.0f}s of CPU training -> "
                  f"restarting this training on the GPU", flush=True)
            p.terminate()
            p.join()
            p = spawn()
            n_restarts += 1
    if p.exitcode != 0 or not out_json.exists():
        raise RuntimeError(f"training subprocess failed (exit code {p.exitcode})")
    return json.load(open(out_json))


# ----------------------------------------------------------------------------- loop
def run(pc: PushConfig):
    cfg = pc.dagger
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "dagger_log.json"
    log: List[Dict] = json.load(open(log_path)) if log_path.exists() else []
    write_json(out / "push_config.json", dataclasses.asdict(pc))
    hooks = {"oversample_window": pc.oversample_window, "oversample_factor": pc.oversample_factor, "bf16_cpu": pc.bf16_cpu,
             "gpu_wait_s": pc.gpu_wait_s, "gpu_race_s": pc.gpu_race_s, "gpu_only": pc.gpu_only}
    last = cfg.iterations if cfg.stop_iter is None else min(cfg.iterations, cfg.stop_iter)
    ddir = lambda i: out / "data" / f"iter{i}"
    cdir = lambda i: out / "ckpt" / f"iter{i}"
    for i in range(cfg.start_iter, last + 1):
        rec: Dict = {"iter": i, "task": cfg.task}
        t_it = time.time()
        t0 = time.time()
        if i == 0:
            ccfg = CollectConfig(task=cfg.task, out_dir=str(ddir(0)), seed_start=cfg.demo_seed_start, num_episodes=cfg.n_demos,
                                 actor=cfg.demo_actor, noise_std=cfg.noise_std, noise_corr=cfg.noise_corr,
                                 noise_scale_range=cfg.noise_scale_range, perturb=cfg.perturb, image_size=cfg.image_size,
                                 cameras=cfg.cameras, num_workers=cfg.num_workers, render_full_res=cfg.render_full_res)
            beta, n_roll = 1.0, cfg.n_demos
        else:
            ov_path = out / "schedule_override.json"   # optional live override: {"betas": [...], "rollouts": [...], "iter_steps": [...]}
            if ov_path.exists():
                ov = json.load(open(ov_path))
                pc = dataclasses.replace(pc, **{k: tuple(v) for k, v in ov.items() if k in ("betas", "rollouts", "iter_steps")})
                print(f"[push] schedule override {ov}", flush=True)
            beta = _pick(pc.betas, i, cfg.beta0 * cfg.beta_decay ** (i - 1))
            n_roll = int(_pick(pc.rollouts, i, cfg.rollouts_per_iter))
            assert n_roll <= pc.seed_stride, 'rollouts would overlap the next iteration seeds'
            ccfg = CollectConfig(task=cfg.task, out_dir=str(ddir(i)), seed_start=cfg.dagger_seed_base + pc.seed_stride * i,
                                 num_episodes=n_roll, actor="mixture" if beta > 0 else "student", beta=beta,
                                 student_ckpt=str(cdir(i - 1) / "ckpt_last.pt"), noise_std=cfg.noise_std,
                                 noise_corr=cfg.noise_corr, noise_scale_range=cfg.noise_scale_range,
                                 noise_in_mixture=cfg.noise_in_mixture, perturb=cfg.perturb, image_size=cfg.image_size,
                                 cameras=cfg.cameras, num_workers=cfg.num_workers, render_full_res=cfg.render_full_res,
                                 student_n_exec=cfg.student_n_exec, student_temporal_ensemble=cfg.student_temporal_ensemble)
        seeds_used = [ccfg.seed_start, ccfg.seed_start + ccfg.num_episodes - 1]
        assert seeds_used[1] < 50000, "training seeds must stay below 50000"
        rec["beta"] = beta
        rec["seeds"] = seeds_used
        summ = collect(ccfg)
        rec["collect"] = {k: summ[k] for k in ("episodes", "successes", "success_rate", "frames", "mean_steps", "disk_mb")}
        rec["collect_time_s"] = time.time() - t0
        t0 = time.time()
        dirs = tuple(str(ddir(j)) for j in range(i + 1) if ddir(j).exists()) + tuple(pc.extra_data_dirs)
        cd = cdir(i)
        if (cd / "ckpt_last.pt").exists() and (cd / "DONE").exists():
            print(f"[push] iter {i}: checkpoint exists, skipping training", flush=True)
            rec["train"] = {"skipped": True}
        else:
            tcfg = dataclasses.replace(cfg.train, data_dirs=dirs, out_dir=str(cd))
            if i > 0:
                tcfg = dataclasses.replace(tcfg, epochs=cfg.epochs_per_iter,
                                           max_steps=_pick(pc.iter_steps, i, cfg.iter_max_steps),
                                           init_ckpt=str(cdir(i - 1) / "ckpt_last.pt") if cfg.warm_start else None)
            elif pc.init_ckpt_iter0:
                tcfg = dataclasses.replace(tcfg, init_ckpt=pc.init_ckpt_iter0)
            tr = train_sub(tcfg, hooks)
            (cd / "DONE").touch()
            rec["train"] = {"steps": tr["steps"], "final_val": tr["final_val"], "frames": tr["meta"]["frames"],
                            "episodes": tr["meta"]["episodes"], "device": tr["meta"].get("device")}
        rec["train_time_s"] = time.time() - t0
        t0 = time.time()
        rec["val"] = {}
        if cfg.val_episodes > 0:
            for cond in cfg.val_conditions:
                er = evaluate(EvalConfig(policy="learned", ckpt=str(cd / "ckpt_last.pt"), task=cfg.task, condition=cond,
                                         seed_start=cfg.val_seed_start, num_episodes=cfg.val_episodes,
                                         num_workers=cfg.num_workers, name=cfg.results_name,
                                         n_exec=cfg.student_n_exec, temporal_ensemble=cfg.student_temporal_ensemble,
                                         method=f"{pc.method_prefix}_iter{i}:{out.name}",
                                         notes=f"exp_push DAgger iter {i} validation (val seeds)"))
                rec["val"][cond] = {"success_rate": er["success_rate"], "successes": er["successes"],
                                    "episodes": er["episodes"], "avg_steps_success": er["avg_steps_success"]}
        rec["eval_time_s"] = time.time() - t0
        rec["iter_time_s"] = time.time() - t_it
        rec["disk_mb"] = dir_size_mb(out)
        log = [r for r in log if r.get("iter") != i] + [rec]
        write_json(log_path, log)
        print(f"[push] ===== iter {i} beta={beta:.3f} collect_succ={rec['collect']['success_rate']:.2f} "
              f"val={ {c: v['success_rate'] for c, v in rec['val'].items()} } time={rec['iter_time_s'] / 60:.1f}min "
              f"disk={rec['disk_mb']:.0f}MB", flush=True)
    return log


if __name__ == "__main__":
    import tyro
    run(tyro.cli(PushConfig))
