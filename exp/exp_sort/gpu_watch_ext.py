"""GPU watcher for MY dagger_ext runs (own processes only): if the current training runs on CPU, is < max_frac done
and a GPU has >= need_mb MB free twice in a row, kill the run and relaunch the same command with --start-iter <current>
(dagger_ext is resumable: collected episodes are kept, the interrupted training restarts and re-checks the GPU).

usage: python gpu_watch_ext.py <log> <first_iter> <last_iter> "<command without --start-iter>"
"""
import os
import re
import signal
import subprocess
import sys
import time

sys.path.insert(0, "/home/qhhu/yushi/proj")
from learn.common import gpu_free_mb  # noqa: E402

LOG, FIRST, LAST, CMD = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
OUT = re.search(r"--out-dir (\S+)", CMD).group(1)
need_mb, max_frac = 2000, 0.6


def run_pids():
    out = subprocess.run(["pgrep", "-f", f"dagger_ext.py --out-dir {OUT}"], capture_output=True, text=True).stdout.split()
    return [int(p) for p in out]


def descendants(pid):
    out = subprocess.run(["ps", "-o", "pid=", "--ppid", str(pid)], capture_output=True, text=True).stdout.split()
    res = []
    for c in map(int, out):
        res += [c] + descendants(c)
    return res


ok = 0
while True:
    time.sleep(15)
    try:
        txt = open(LOG).read()
    except FileNotFoundError:
        continue
    done = len(re.findall(r"\[dagger_ext\] ===== iter", txt))
    if FIRST + done > LAST or not run_pids():
        print(time.strftime("%H:%M:%S"), "run finished or not running -> exit", flush=True)
        break
    tail = txt.split("[device]")[-1] if "[device]" in txt else ""
    dev = re.findall(r"\[device\] (.*)", txt)
    last_expect = re.findall(r"-> expect (GPU|CPU)", txt)
    on_cpu = bool(last_expect) and last_expect[-1] == "CPU" and "[train] done" not in txt.split("-> expect")[-1]
    steps = re.findall(r"step (\d+)/(\d+)", txt.split("-> expect")[-1]) if last_expect else []
    frac = int(steps[-1][0]) / int(steps[-1][1]) if steps else 0.0
    free = gpu_free_mb()
    big = max(free.values()) if free else 0
    ok = ok + 1 if (on_cpu and frac < max_frac and big >= need_mb) else 0
    if ok >= 2:
        cur = FIRST + done
        pids = run_pids()
        kids = [c for p in pids for c in descendants(p)]
        print(time.strftime("%H:%M:%S"), f"GPU free {free}; CPU training of iter {cur} at {frac:.0%} -> restart "
              f"(kill {pids} + {kids})", flush=True)
        for p in kids + pids:
            try:
                os.kill(p, signal.SIGTERM)
            except ProcessLookupError:
                pass
        time.sleep(5)
        with open(LOG, "a") as f:
            f.write(f"\n[gpu_watch] {time.strftime('%H:%M:%S')} restarted with --start-iter {cur} (GPU free {free})\n")
        subprocess.Popen(f"cd /home/qhhu/yushi/proj && MUJOCO_GL=egl nohup {CMD} --start-iter {cur} >> {LOG} 2>&1 &",
                         shell=True)
        ok = 0
        time.sleep(60)
