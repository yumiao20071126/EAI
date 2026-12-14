"""20 Hz SO-101 targets in URDF radians, ordered [left6, right6]."""
from functools import lru_cache

import numpy as np

from baseline.kinematics import SO101Kinematics
from sim2real.calibration import HIGH, JAW_RAD, LOW, PARK_RAD, load_profile

STEP = np.tile(np.deg2rad([5., 5., 5., 5., 6., 12.]), 2)
INACTIVE = np.r_[PARK_RAD, 0.].astype(np.float32)
PROTOCOL = "joint-path-v2"


class UnreachableReset(ValueError):
    """The measured pose is more than one allowed step from the command envelope."""
    def __init__(self, indices):
        self.indices = [int(i) for i in indices]
        super().__init__(self.indices)

    def __str__(self):
        return f"Initial pose cannot reach joint limits in one step; reset required (joints {self.indices})"


@lru_cache(maxsize=1)
def _kinematics():
    return SO101Kinematics()


def limits(profile=None):
    """Intersect named rig calibration and URDF ranges, leaving a 2° servo margin."""
    k = _kinematics()
    profile = profile or load_profile()
    out = []
    for side in ("left", "right"):
        d = profile.arms[side].offset
        margin = np.deg2rad(2.05)
        lo = np.maximum(k.lower + margin, np.deg2rad(LOW[:5] + d))
        hi = np.minimum(k.upper - margin, np.deg2rad(HIGH[:5] + d))
        jaw_lo = max(JAW_RAD[0], k.gripper_joint["lower"] + margin)
        out.append((np.r_[lo, jaw_lo], np.r_[hi, JAW_RAD[-1]]))
    lower, upper = (np.concatenate(pair) for pair in zip(*out))
    if not np.all(lower < upper):
        raise ValueError("Empty calibrated joint interval")
    return lower, upper


def _checked(value):
    a = np.asarray(value, dtype=np.float64)
    if a.shape[-1:] != (12,) or not np.isfinite(a).all():
        raise ValueError("Expected finite 12-joint positions")
    return a


def project(series, bounds=None):
    return np.clip(_checked(series), *(bounds or limits())).astype(np.float32)


def _follow(targets, anchor, right_only, bounds):
    """One causal limiter for labels, execution and chunk boundaries.

    The first anchor is the reset pose, then the previous issued command.
    Only the active arm(s) are commanded. No silent jump into the envelope
    when even the nearest valid pose is more than a step away.
    """
    use = slice(6, None) if right_only else slice(None)
    lo, hi = (b[use] for b in bounds)
    prev = anchor[use].astype(float)
    step = STEP[use]
    bad = np.flatnonzero((prev < lo - step - 1e-6) | (prev > hi + step + 1e-6))
    if len(bad):
        raise UnreachableReset(bad + (6 if right_only else 0))
    out = np.clip(targets, *bounds).astype(np.float32)
    for row in out:
        prev = np.clip(row[use], prev - step, prev + step)
        row[use] = prev
    return out


def reachable_targets(observations, targets):
    """Per-frame supervision mask shared by training and held-out scoring."""
    return np.all(np.abs(targets - observations) <= STEP + 1e-6, axis=1)


def rollout_labels(states, expert, issued, task, *, bounds=None):
    """Independent DAgger corrections anchored to what actually moved the arm.

    A student step invalidates later labels in that chunk. The next query
    starts at the student's last command, not an unexecuted expert proposal.
    """
    measured, expert, issued = map(_checked, (states, expert, issued))
    if (measured.ndim != 2 or not len(measured) or measured.shape != expert.shape
            or measured.shape != issued.shape or task not in ("lift", "stack", "sort")):
        raise ValueError("Invalid DAgger trajectory")
    lo, hi = bounds or limits()
    active = slice(None) if task == "sort" else slice(6, None)
    previous = np.concatenate([measured[:1], issued[:-1]])
    invalid = (issued < lo-1e-6) | (issued > hi+1e-6) | (np.abs(issued-previous) > STEP+1e-6)
    if invalid[:, active].any():
        raise ValueError("Out-of-range or discontinuous issued DAgger commands")
    q = project(measured, (lo, hi))
    # Vectorized equivalent of issuing bounded_chunk(expert[t:t+1], ...)
    # at each recorded observation, even after a student override.
    target = np.clip(expert, measured - STEP, measured + STEP)
    target = np.clip(np.clip(target, lo, hi), previous - STEP, previous + STEP)
    if task != "sort":
        q[:, :6] = INACTIVE
        target[:, :6] = INACTIVE
    return q, target.astype(np.float32)


def corrected_episode(states, commands, task, *, use_motion, bounds=None):
    """Constrain a complete trajectory before creating overlapping windows."""
    states, commands = _checked(states), _checked(commands)
    if states.shape != commands.shape or states.ndim != 2 or not len(states):
        raise ValueError("Invalid episode arrays")
    if task not in ("lift", "stack", "sort"):
        raise ValueError(f"Unknown task {task}")
    bounds = bounds or limits()
    q = project(states, bounds)
    target = project(commands, bounds)
    if use_motion:
        # Real demos only. A stalled jaw still needs its recorded closing command.
        for start in (0, 6):
            target[:-1, start:start+5] = q[1:, start:start+5]
            target[-1, start:start+5] = q[-1, start:start+5]
    # Respect per-frame tracking first. If recorded tracking and slew bounds
    # conflict, continuity of the issued command sequence takes precedence.
    target = q + np.clip(target - q, -STEP, STEP)
    right_only = task != "sort"
    target = _follow(target, q[0], right_only, bounds)
    if right_only:
        q[:, :6] = INACTIVE
        target[:, :6] = INACTIVE
    return q, target


def bounded_chunk(chunk, measured, right_only, *, previous=None, bounds=None):
    """Constrain an action chunk without advancing any execution state."""
    chunk, measured = _checked(chunk), _checked(measured)
    anchor = measured if previous is None else _checked(previous)
    if chunk.ndim != 2 or not len(chunk) or measured.ndim != 1 or anchor.ndim != 1:
        raise ValueError("Expected [K,12] targets and one joint vector")
    bounds = bounds or limits()
    targets = chunk.copy()
    targets[0] = measured + np.clip(targets[0] - measured, -STEP, STEP)
    out = _follow(targets, anchor, right_only, bounds)
    if right_only:
        out[:, :6] = measured[:6]
    return out
