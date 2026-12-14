"""Paired 30 Hz V2 tests with simulated sensors. Never opens hardware ports."""
from __future__ import annotations

import faulthandler
import json
import os
from pathlib import Path
import sys
import time

from learn.common import write_json
from learn.provenance import code_id, digest, guard
from sim2real.validate import run

ROOT = Path(__file__).resolve().parents[1]


def benchmark(suite, mode, checkpoint=None, seeds=range(101000, 101050), conditions=("none", "real")):
    if mode not in ("ik", "hybrid") or (checkpoint is not None) != (mode == "hybrid"):
        raise ValueError("Use IK without weights or hybrid with mixed144 weights")
    console = ROOT / "robot_console/scripts"
    sys.path.insert(0, str(console))
    from robot_console import TASKS, PolicyFileAdapter
    if not hasattr(PolicyFileAdapter, "set_normalized_scales"):
        raise RuntimeError("V2 console required")
    os.environ["TRACK1_POLICY"] = mode
    os.environ.pop("TRACK1_IK_PREVIEW", None)
    if checkpoint is not None:
        root = suite.work / "console-weights"
        link = root / suite.task / "ckpt_last.pt"
        link.parent.mkdir(parents=True, exist_ok=True)
        if not link.is_symlink() or link.resolve() != checkpoint.resolve():
            link.symlink_to(checkpoint.resolve())  # refuses to overwrite any unexpected file
        os.environ["TRACK1_CKPT_DIR"] = str(root)
    dest = suite.output / ("v2-" + mode)
    seeds = list(seeds)
    console_hashes = {f.name: digest(f) for f in console.glob("*.py") if not f.name.startswith(".")}
    adapter = PolicyFileAdapter(ROOT / "dummy_eval.py")
    for condition in conditions:
        folder = dest / condition
        key = dict(task=suite.task, mode=mode, condition=condition, seconds=45, hz=30,
                   seeds=seeds, code=code_id(), console=console_hashes,
                   checkpoint=digest(checkpoint) if checkpoint else None)
        guard(folder, key)
        rows = []
        for seed in seeds:
            file = folder / f"{seed}.json"
            if file.is_file():
                row = json.loads(file.read_text())
                if (row["seed"], row["condition"], row["task"]) != (seed, condition, suite.task):
                    raise ValueError(f"Corrupt result {file}")
            else:
                last = time.monotonic()
                def heartbeat(_env, _obs, frame, *_):
                    nonlocal last
                    if time.monotonic() - last >= 5:
                        print(suite.task, mode, condition, seed, "frame", frame, flush=True)
                        faulthandler.dump_traceback_later(180, exit=True)
                        last = time.monotonic()

                faulthandler.dump_traceback_later(180, exit=True)
                try:
                    row = run(suite.task, TASKS[suite.task], adapter, seed, condition, 45, capture=heartbeat)
                    if mode == "hybrid":
                        row["bc_stats"] = adapter.policy.policy.diagnostics.copy()
                    row["passed"] = bool(row["success"] and not row["arm_contact"] and
                                         (row["min_hull_mm"] is None or row["min_hull_mm"] >= 10))
                except (AssertionError, RuntimeError) as error:
                    # Report explicit controller stops and command violations.
                    # Unrelated renderer or driver errors must fail the job.
                    if not isinstance(error, AssertionError) and not getattr(adapter.policy, "fault", None):
                        raise
                    row = dict(task=suite.task, condition=condition, seed=seed, success=False, passed=False,
                               policy_stop=str(error))
                finally:
                    faulthandler.cancel_dump_traceback_later()
                write_json(file, row)
                print(suite.task, mode, condition, seed, row["passed"], row.get("policy_stop", ""), flush=True)
            rows.append(row)
        summary = dict(**key, episodes=len(rows), successes=sum(r["success"] for r in rows),
                       passed=sum(r["passed"] for r in rows), stops=sum("policy_stop" in r for r in rows),
                       per_episode=rows)
        write_json(dest / f"{condition}.json", summary)
        print("V2", suite.task, mode, condition, summary["passed"], "/", len(rows), flush=True)
