"""learn.dagger with GPU-opportunistic training (wrapper; learn/ is not modified).

Before every training stage, poll nvidia-smi for up to EXP_GPU_WAIT_S seconds (default 240) for a GPU with
>= EXP_GPU_MIN_FREE_MB (default 1800) MB free.
* GPU found: the training subprocess grabs its CUDA context immediately at start-up (before loading data; same
  allocator cap as learn.common.pick_device, process < ~1.1 GB) and trains with the configured epochs, capped at
  EXP_GPU_STEP_CAP (default 8000) optimizer steps for DAgger iterations >= 1, 30-min wall-clock safety limit.
  If that early CUDA init fails (memory taken in the meantime) the stage trains on CPU with the CPU settings below.
* No GPU: CPU training, optimizer steps capped at EXP_CPU_STEP_CAP (default 5000) for DAgger iterations >= 1.
Iteration 0 (no init ckpt) keeps its configured epochs on either device.  Every decision is appended to
<out_dir>/device_log.jsonl.  All other behaviour = learn.dagger.run_dagger (same CLI).
History: before 17:10 UTC the early CUDA init did not exist; iteration 2 of the main run hit OOM at CUDA init and
learn.train fell back to CPU with the GPU settings (uncapped 8 epochs).
"""
from __future__ import annotations

import dataclasses
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/qhhu/yushi/proj")
import learn.dagger as D  # noqa: E402
from learn.common import gpu_free_mb  # noqa: E402

_orig_train_subprocess = D.train_subprocess
WAIT_S = float(os.environ.get("EXP_GPU_WAIT_S", "240"))
MIN_FREE = int(os.environ.get("EXP_GPU_MIN_FREE_MB", "1800"))
CPU_CAP = int(os.environ.get("EXP_CPU_STEP_CAP", "5000"))
GPU_CAP = int(os.environ.get("EXP_GPU_STEP_CAP", "8000"))


def _cpu_cfg(tcfg):
    warm = tcfg.init_ckpt is not None
    return dataclasses.replace(tcfg, device="cpu", max_minutes=None,
                               max_steps=(min(tcfg.max_steps or CPU_CAP, CPU_CAP) if warm else tcfg.max_steps))


# ---------------------------------------------------------------- runs inside the spawned TRAINING subprocess only
# (multiprocessing 'spawn' re-imports this file as __mp_main__ in every child; EXP_EARLY_CUDA is set only while the
#  training subprocess is being spawned, never for collection / eval workers)
if __name__ == "__mp_main__" and os.environ.get("EXP_EARLY_CUDA"):
    _dev = os.environ["EXP_EARLY_CUDA"]
    _ok = False
    try:
        import torch
        _i = int(_dev.split(":")[1])
        _total = torch.cuda.get_device_properties(_i).total_memory
        torch.cuda.set_per_process_memory_fraction(max(0.005, min(1.0, (1100 - 400) * 2**20 / _total)), _i)
        torch.zeros(1, device=_dev)
        # reserve the allocator budget now (kept in torch's cache): the end-of-epoch val pass (batch 256) needs more
        # than the training steps; at 17:16 it hit OOM because other processes had taken the GPU meanwhile.
        _buf = torch.empty(int(640 * 2**20), dtype=torch.uint8, device=_dev)
        del _buf
        _ok = True
        print(f"[dagger_gpu] early CUDA context on {_dev} OK", flush=True)
    except Exception as e:  # pragma: no cover
        print(f"[dagger_gpu] early CUDA init on {_dev} failed ({str(e)[:80]}) -> CPU settings", flush=True)
    if not _ok:
        import learn.train as _T
        _orig_train = _T.train

        def _train_cpu(cfg):
            return _orig_train(_cpu_cfg(cfg))

        _T.train = _train_cpu


def _gpu_train_subprocess(tcfg):
    t0 = time.time()
    idx, free = None, {}
    while True:
        free = gpu_free_mb()
        if free:
            i = max(free, key=lambda k: free[k])
            if free[i] >= MIN_FREE:
                idx = i
                break
        if time.time() - t0 > WAIT_S:
            break
        time.sleep(3)
    warm = tcfg.init_ckpt is not None
    if idx is not None:
        tcfg = dataclasses.replace(tcfg, device=f"cuda:{idx}", max_minutes=30.0,
                                   max_steps=(min(tcfg.max_steps or GPU_CAP, GPU_CAP) if warm else tcfg.max_steps))
        dev = f"cuda:{idx}"
    else:
        tcfg = _cpu_cfg(tcfg)
        dev = "cpu"
    rec = {"time": time.strftime("%H:%M:%S", time.gmtime()), "out_dir": tcfg.out_dir, "device": dev,
           "waited_s": round(time.time() - t0, 1), "gpu_free_mb": free, "max_steps": tcfg.max_steps,
           "epochs": tcfg.epochs, "warm_start": warm}
    print(f"[dagger_gpu] training stage {tcfg.out_dir}: {rec}", flush=True)
    log = Path(tcfg.out_dir).parents[1] / "device_log.jsonl"
    with open(log, "a") as f:
        f.write(json.dumps(rec) + "\n")
    if idx is not None:
        os.environ["EXP_EARLY_CUDA"] = dev
    try:
        return _orig_train_subprocess(tcfg)
    finally:
        os.environ.pop("EXP_EARLY_CUDA", None)


D.train_subprocess = _gpu_train_subprocess

if __name__ == "__main__":
    import tyro
    D.run_dagger(tyro.cli(D.DaggerConfig))
