"""`python -m learn.dagger` with ONE scheduling change (infrastructure only, no effect on what is computed):
learn.dagger's collect() and evaluate() calls (the only phases that start env worker pools) each hold an exclusive
flock on exp/r2_sort/workers.lock while they run. All r2_sort jobs that start env workers (both training runs and
the confirmatory evals, which use `flock <lockfile> ...`) take the same lock, so r2_sort never runs more than one
6-worker env pool at a time, while a training of one run may overlap env work of the other.
Same CLI as learn.dagger (tyro DaggerConfig); run from /home/qhhu/yushi/proj.
"""
import contextlib
import fcntl
import sys
import time
from pathlib import Path

PROJ = Path("/home/qhhu/yushi/proj")
sys.path.insert(0, str(PROJ))
LOCK = PROJ / "exp" / "r2_sort" / "workers.lock"

import learn.dagger as D  # noqa: E402


@contextlib.contextmanager
def _worker_lock(what):
    t0 = time.time()
    with open(LOCK, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        waited = time.time() - t0
        if waited > 1:
            print(f"[r2_sort lock] waited {waited:.0f}s for the env-worker lock ({what})", flush=True)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


_collect, _evaluate = D.collect, D.evaluate


def collect(cfg):
    with _worker_lock(f"collect {cfg.out_dir}"):
        return _collect(cfg)


def evaluate(cfg):
    with _worker_lock(f"val {cfg.condition}"):
        return _evaluate(cfg)


D.collect, D.evaluate = collect, evaluate

if __name__ == "__main__":
    import tyro
    D.run_dagger(tyro.cli(D.DaggerConfig))
