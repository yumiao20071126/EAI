"""Audit the real training split, without decoding videos or writing a dataset."""
import argparse
from collections import Counter
from io import BytesIO
import json
from zipfile import ZipFile

import numpy as np
import pyarrow.parquet as pq

from cluster.prepare_real import EXCLUDE, sample_indices, to_sim
from learn.joint_space import STEP, bounded_chunk, corrected_episode, limits
from sim2real.calibration import load_profile


def audit(archive, task, mode):
    profile = load_profile()
    lo, hi = limits(profile)
    active = slice(6, None) if task != "sort" else slice(None)
    counts = Counter()
    for path in sorted(archive.namelist()):
        if not path.startswith(f"eai/{task}/data/") or not path.endswith(".parquet"):
            continue
        table = pq.ParquetFile(BytesIO(archive.read(path))).read(
            columns=["episode_index", "frame_index", "observation.state", "action"]).to_pydict()
        ids = np.asarray(table["episode_index"])
        states, actions = (to_sim(table[key], profile) for key in ("observation.state", "action"))
        for eid in np.unique(ids):
            if eid % 5 == 0 or eid in EXCLUDE.get(task, {}):
                continue
            rows = np.flatnonzero(ids == eid)
            if not np.array_equal(np.asarray(table["frame_index"])[rows], np.arange(len(rows))):
                raise ValueError(f"Non-contiguous episode {eid} in {path}")
            idx = rows[sample_indices(len(rows))]
            q, targets = corrected_episode(states[idx], actions[idx], task, use_motion=mode == "motion",
                                           bounds=(lo, hi))
            counts["episodes"] += 1
            counts["frames"] += len(q)
            counts["pairs"] += len(q) - 1
            counts["out_of_range"] += int(np.any(((targets < lo-1e-6) | (targets > hi+1e-6))[:, active], 1).sum())
            counts["masked_frames"] += int(np.any((np.abs(targets-q) > STEP+1e-6)[:, active], 1).sum())
            delta = np.abs(np.diff(targets, axis=0))
            counts["excess_steps"] += int(np.any((delta > STEP+1e-6)[:, active], 1).sum())
            prev = None
            for t in range(0, len(q), 2):
                chunk = targets[t:t+2]
                issued = bounded_chunk(chunk, q[t], task != "sort", previous=prev, bounds=(lo, hi))
                counts["replay_changes"] += int(np.any(np.abs(issued-chunk)[:, active] > 1e-5, 1).sum())
                prev = issued[-1]
    if not counts["pairs"]:
        raise ValueError(f"No training pairs for {task}")
    return dict(counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset")
    parser.add_argument("--mode", choices=["motion", "bounded"], default="motion")
    args = parser.parse_args()
    with ZipFile(args.dataset) as source:
        results = {task: audit(source, task, args.mode) for task in ("lift", "stack", "sort")}
    print(json.dumps(results, indent=2))
    if any(r[k] for r in results.values() for k in ("out_of_range", "excess_steps", "replay_changes")):
        raise SystemExit(1)
