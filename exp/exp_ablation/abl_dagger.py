"""exp_ablation wrapper around learn.dagger.run_dagger (learn/ itself is NOT modified).

Same DAgger loop, same CLI (tyro DaggerConfig), same train() code and hyper-parameters. Two infrastructure-only changes:

1. Complete collections: every collection is re-run (resumable, existing ep_*.npz are skipped) until the directory holds
   ALL requested episodes, before training starts. On the shared, almost full GPUs, EGL env creation can fail in a worker;
   learn.collect then just skips that episode, which would silently shrink the data budget of an ablation.

2. GPU-aware training subprocess (replaces learn.train.train_subprocess):
   - the spawned child picks its device (same rule as --train.device auto: a GPU only if >= 1.7 GB is free, allocator
     capped) BEFORE loading the data and immediately reserves its capped GPU memory in the caching allocator, so the memory
     it saw free is not taken by someone else while the dataset loads;
   - if a training runs on CPU and a GPU becomes free (>= 1.7 GB) while >= 8 min of CPU work remain, the CPU run is stopped
     and the SAME training (same config/seed, from scratch) is restarted on that GPU. Upgrades of my two lanes are
     serialized with a file lock. If the GPU memory disappears again, learn.train falls back to CPU by itself (OOM).
"""
import dataclasses
import fcntl
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/qhhu/yushi/proj")
import learn.dagger as D  # noqa: E402
from learn.common import gpu_free_mb, write_json  # noqa: E402

GPU_MIN_FREE_MB = 1700           # same threshold as learn.common.pick_device(device="auto")
UPGRADE_MIN_REMAINING_S = 480    # only restart a CPU training on a GPU if >= 8 min of CPU work remain
POLL_S = 5
LOCK = "/home/qhhu/yushi/proj/exp/exp_ablation/gpu_upgrade.lock"

_orig_collect = D.collect


def collect_complete(ccfg):
    summ = None
    for attempt in range(8):
        summ = _orig_collect(ccfg)
        seeds = range(ccfg.seed_start, ccfg.seed_start + ccfg.num_episodes)
        missing = [s for s in seeds if not (Path(ccfg.out_dir) / f"ep_{s:06d}.npz").exists()]
        if not missing:
            return summ
        print(f"[abl] collection incomplete: {len(missing)} of {ccfg.num_episodes} episodes missing in {ccfg.out_dir} "
              f"(first {missing[:5]}); retry {attempt + 1}/8 in 30 s", flush=True)
        time.sleep(30)
    raise RuntimeError(f"collection in {ccfg.out_dir} still incomplete after retries")


def _free_gpu():
    free = gpu_free_mb() or {}
    if not free:
        return None
    idx = max(free, key=lambda i: free[i])
    return idx if free[idx] >= GPU_MIN_FREE_MB else None


def _train_entry(cfg, out_json):
    """Spawned child: take the device first (and reserve the capped GPU memory), then the unchanged learn.train.train()."""
    import torch
    from learn.common import pick_device
    from learn.train import train
    dev = pick_device(cfg.device, cfg.gpu_mem_cap_mb, verbose=True)
    if dev.type == "cuda":
        try:
            x = torch.empty(int((cfg.gpu_mem_cap_mb - 460) * 2 ** 20), dtype=torch.uint8, device=dev)
            del x  # stays reserved in PyTorch's caching allocator (within the allocator cap)
            print(f"[abl] reserved GPU memory on {dev}", flush=True)
        except Exception as e:  # pragma: no cover
            print(f"[abl] GPU memory reservation failed ({e}); continuing (learn.train falls back to CPU on OOM)",
                  flush=True)
        cfg = dataclasses.replace(cfg, device=str(dev))
    else:
        cfg = dataclasses.replace(cfg, device="cpu")
    res = train(cfg)
    write_json(out_json, res)


def _remaining_cpu_s(out_dir: Path, t_child: float):
    """Estimated remaining seconds of a CPU training (None if not on CPU / unknown yet)."""
    cj = out_dir / "config.json"
    if not cj.exists() or cj.stat().st_mtime < t_child:
        return None
    try:
        c = json.load(open(cj))
        if c["meta"].get("device") != "cpu":
            return None
        total = c["meta"]["steps_per_epoch"] * c["train"]["epochs"]
        if c["train"].get("max_steps"):
            total = min(total, c["train"]["max_steps"])
        lj = out_dir / "log.json"
        if lj.exists() and lj.stat().st_mtime >= t_child:
            v = [r for r in json.load(open(lj)).get("val", []) if r.get("step")]
            if v:
                return (total - v[-1]["step"]) * v[-1]["time"] / v[-1]["step"]
        return total * 0.35 - (time.time() - cj.stat().st_mtime)
    except Exception:
        return None


def train_subprocess_gpu_aware(cfg):
    out_dir = Path(cfg.out_dir)
    out_json = out_dir / "train_result.json"
    out_dir.mkdir(parents=True, exist_ok=True)
    if out_json.exists():
        out_json.unlink()
    ctx = mp.get_context("spawn")
    t_child = time.time()
    p = ctx.Process(target=_train_entry, args=(cfg, str(out_json)))
    p.start()
    upgraded = cfg.device != "auto"
    while True:
        p.join(POLL_S)
        if p.exitcode is not None:
            break
        if upgraded:
            continue
        rem = _remaining_cpu_s(out_dir, t_child)
        if rem is None or rem < UPGRADE_MIN_REMAINING_S or _free_gpu() is None:
            continue
        with open(LOCK, "w") as lf:
            try:
                fcntl.flock(lf, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                continue  # my other lane is upgrading right now
            idx = _free_gpu()
            if idx is None:
                continue
            print(f"[abl] {time.strftime('%H:%M:%S', time.gmtime())} GPU {idx} has >= {GPU_MIN_FREE_MB} MB free; "
                  f"restarting this training on cuda:{idx} (CPU run had ~{rem / 60:.0f} min left)", flush=True)
            p.terminate()
            p.join()
            t_child = time.time()
            p = ctx.Process(target=_train_entry, args=(dataclasses.replace(cfg, device=f"cuda:{idx}"), str(out_json)))
            p.start()
            upgraded = True
            time.sleep(25)  # hold the lock until the child has created its context and reserved its memory
    if p.exitcode != 0 or not out_json.exists():
        raise RuntimeError(f"training subprocess failed (exit code {p.exitcode}); see its output above")
    return json.load(open(out_json))


D.collect = collect_complete
D.train_subprocess = train_subprocess_gpu_aware

if __name__ == "__main__":
    import tyro
    D.run_dagger(tyro.cli(D.DaggerConfig))
