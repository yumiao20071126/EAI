"""Compare the two Stack target conventions on aligned training recordings."""
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pyarrow.parquet as pq

from cluster.prepare_real import sample_indices, to_sim
from learn.common import write_json
from learn.joint_space import STEP, corrected_episode, reachable_targets
from sim2real.calibration import JAW_RAD, load_profile


def phase_labels(q, jaw):
    # Use only single close/reopen cycles. These are command phases, not object contact labels.
    transitions = np.diff((jaw > JAW_RAD[1]).astype(int))
    closes = np.flatnonzero(transitions == -1) + 1
    opens = np.flatnonzero(transitions == 1) + 1
    phase = np.full(len(q), "ambiguous", dtype="<U12")
    if len(closes) != 1 or not len(opens) or opens[-1] < closes[0]:
        return phase
    close, release = closes[0], opens[-1]
    half = int(np.ceil((JAW_RAD[-1] - JAW_RAD[0]) / (2 * STEP[-1])))
    if release - close < 2 * half:
        return phase
    phase[:close] = "approach"
    phase[close:release] = "transport"
    phase[release:] = "exit"
    still = (np.diff(jaw) == 0) & (np.diff(q, axis=0) == 0).all(axis=1)
    phase[np.flatnonzero(still) + 1] = "still"
    phase[max(0, close-half):close+half] = "closing"
    phase[release-half:release+half] = "opening"
    return phase


def audit():
    root = Path("work/real-start-v1/stack/real/train")
    profile = load_profile()
    checked, ambiguous = set(), []
    phases, displacements = [], []
    timestamp_error = 0.
    with ZipFile("dataset.zip") as archive:
        for name in sorted(archive.namelist()):
            if not name.startswith("eai/stack/data/") or not name.endswith(".parquet"):
                continue
            cols = ("episode_index", "frame_index", "timestamp", "observation.state", "action")
            table = pq.ParquetFile(BytesIO(archive.read(name))).read(columns=list(cols))
            data = {k: np.array(table[k].to_pylist()) for k in cols}
            for eid in np.unique(data["episode_index"]):
                if eid % 5 == 0:
                    continue
                assert eid not in checked
                checked.add(eid)
                rows = np.flatnonzero(data["episode_index"] == eid)
                assert np.array_equal(data["frame_index"][rows], np.arange(len(rows)))
                errors = np.abs(data["timestamp"][rows] - np.arange(len(rows)) / 30.)
                timestamp_error = max(timestamp_error, float(errors.max()))
                ix = rows[sample_indices(len(rows))]
                states = to_sim(data["observation.state"][ix], profile)
                commands = to_sim(data["action"][ix], profile)
                with np.load(root / f"ep_{eid:06d}.npz") as saved:
                    assert np.array_equal(saved["state"], states)
                    assert np.array_equal(saved["expert_action"], commands)
                q, motion = corrected_episode(states, commands, "stack", use_motion=True)
                _, bounded = corrected_episode(states, commands, "stack", use_motion=False)
                valid = reachable_targets(q, motion)
                assert np.array_equal(valid, reachable_targets(q, bounded))
                assert np.array_equal(motion[:, -1], bounded[:, -1])
                phase = phase_labels(states[:, 6:11], commands[:, -1])
                if phase[0] == "ambiguous":
                    ambiguous.append(int(eid))
                steps = [np.rad2deg(np.abs(t - q)[:, 6:11]).mean(axis=1) for t in (motion, bounded)]
                phases.append(phase[valid])
                displacements.append(np.column_stack(steps)[valid])
    assert len(checked) == 80 and timestamp_error < 1e-6
    phase = np.concatenate(phases)
    steps = np.concatenate(displacements)
    rows = []
    for label in ["all", *np.unique(phase)]:
        subset = steps if label == "all" else steps[phase == label]
        motion, bounded = subset.mean(axis=0, dtype=np.float64)
        rows.append(dict(phase=str(label), frames=len(subset), motion_deg=float(motion), bounded_deg=float(bounded)))
    return dict(episodes=len(checked), ambiguous=ambiguous, max_timestamp_error_s=timestamp_error, rows=rows)


if __name__ == "__main__":
    result = audit()
    write_json(Path("results/stack-labels/label_audit.json"), result)
    print(result)
