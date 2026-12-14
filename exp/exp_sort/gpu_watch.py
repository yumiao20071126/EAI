"""Move MY main DAgger run's training from CPU to GPU when a GPU frees up (own processes only).

If the current training of exp/exp_sort/main runs on CPU (last "[device]" line says CPU) and it is less than
`max_frac` done, and some GPU has >= `need_mb` MB free in two consecutive checks, kill the dagger process + its
training child and relaunch the identical command with --start-iter <current iteration> (resumable: data kept,
finished iterations untouched, the interrupted training restarts with --train.device auto).
"""
import os
import re
import signal
import subprocess
import sys
import time

sys.path.insert(0, "/home/qhhu/yushi/proj")
from learn.common import gpu_free_mb  # noqa: E402

LOG = "/home/qhhu/yushi/proj/exp/exp_sort/main.log"
CMD = ("/home/qhhu/yushi/proj/.venv/bin/python -m learn.dagger --task sort --out-dir exp/exp_sort/main "
       "--n-demos 200 --iterations 3 --rollouts-per-iter 100 --train.epochs 12 --iter-max-steps 4000 "
       "--val-episodes 100 --results-name exp_sort_val --num-workers 6 "
       "--demo-seed-start 20000 --dagger-seed-base 20000 --train.device auto")
need_mb, max_frac = 2000, 0.6


def dagger_pid():
    out = subprocess.run(["pgrep", "-f", "learn.dagger --task sort --out-dir exp/exp_sort/main"],
                         capture_output=True, text=True).stdout.split()
    return [int(p) for p in out]


def children(pid):
    out = subprocess.run(["ps", "-o", "pid=", "--ppid", str(pid)], capture_output=True, text=True).stdout.split()
    return [int(p) for p in out]


ok_count = 0
while True:
    time.sleep(15)
    txt = open(LOG).read()
    done_iters = len(re.findall(r"\[dagger\] ===== iter", txt))
    if done_iters >= 4 or not dagger_pid():
        print(time.strftime("%H:%M:%S"), "main run finished or not running -> watcher exits", flush=True)
        break
    dev = re.findall(r"\[device\] (.*)", txt)
    steps = re.findall(r"step (\d+)/(\d+)", txt.split("[device]")[-1]) if dev else []
    on_cpu = bool(dev) and "using CPU" in dev[-1] and "[train] done" not in txt.split("[device]")[-1]
    frac = (int(steps[-1][0]) / int(steps[-1][1])) if steps else 0.0
    free = gpu_free_mb()
    big = max(free.values()) if free else 0
    ok_count = ok_count + 1 if (on_cpu and frac < max_frac and big >= need_mb) else 0
    if ok_count >= 2:
        pids = dagger_pid()
        kids = [c for p in pids for c in children(p)]
        print(time.strftime("%H:%M:%S"), f"GPU free {free}, CPU training at {frac:.0%} of iter {done_iters} -> "
              f"restart on GPU (kill {pids} + {kids})", flush=True)
        for p in kids + pids:
            try:
                os.kill(p, signal.SIGTERM)
            except ProcessLookupError:
                pass
        time.sleep(5)
        with open(LOG, "a") as f:
            f.write(f"\n[gpu_watch] {time.strftime('%H:%M:%S')} restarted with --start-iter {done_iters} "
                    f"(GPU free {free})\n")
        subprocess.Popen(f"cd /home/qhhu/yushi/proj && MUJOCO_GL=egl nohup {CMD} --start-iter {done_iters} "
                         f">> {LOG} 2>&1 &", shell=True)
        ok_count = 0
        time.sleep(60)
