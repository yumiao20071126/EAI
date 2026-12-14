"""Block (bounded) until every given run has completed iteration >= target (dagger_log.json), or its driver exited.
Prints key log lines (iteration summaries, errors, device choices) that appeared since the call started.
Usage: python exp/r2_stack/wait_iter.py <target_iter> <max_seconds> run [run ...]"""
import json
import subprocess
import sys
import time
from pathlib import Path

D = Path("/home/qhhu/yushi/proj/exp/r2_stack")
KEYS = ("[dagger] =====", "[driver]", "[device]", "Traceback", "Error", "FAILED", "OOM", "falling back", "make_env failed",
        "re-running", "[eval] dagger_iter")


def done_iters(run):
    p = D / run / "dagger_log.json"
    try:
        return {r["iter"] for r in json.load(open(p)) if r.get("val")}
    except Exception:
        return set()


def driver_alive(run):
    return subprocess.run(["pgrep", "-f", f"run_recipe.sh {run} "], capture_output=True).returncode == 0


target, max_s, runs = int(sys.argv[1]), float(sys.argv[2]), sys.argv[3:]
start = {r: (D / f"{r}.log").stat().st_size for r in runs}
t0 = time.time()
while time.time() - t0 < max_s:
    if all((max(done_iters(r), default=-1) >= target) or not driver_alive(r) for r in runs):
        break
    time.sleep(10)
for r in runs:
    with open(D / f"{r}.log", errors="replace") as f:
        f.seek(start[r])
        for line in f:
            if any(k in line for k in KEYS):
                print(f"[{r}] {line.rstrip()[:230]}")
    print(f"[{r}] completed iters {sorted(done_iters(r))} driver_alive={driver_alive(r)}")
print(time.strftime("%H:%M:%S UTC", time.gmtime()), f"waited {time.time() - t0:.0f}s")
