"""Explicit hybrid: visual IK reference with bounded, direction-consistent BC corrections.

The baseline owns gripper timing, staging and precise placement. This method
must be evaluated separately from the unassisted learned policy.
"""
import numpy as np

from baseline.policy import SL
from learn.joint_space import limits, project
from .calibration import load_profile
from .controller import ConsoleIK


class GuidedPolicy:
    def __init__(self, task, student, profile=None):
        self.task = task
        self.student = student
        self.profile = profile or load_profile()
        self.sides = ("left", "right") if task == "sort" else ("right",)
        self.reset()

    def reset(self):
        self.student.reset()
        self.reference = ConsoleIK(self.task, self.profile)
        self.sync_limits()
        self.previous = None
        self.diagnostics = dict(queries=0, moving=0, assisted=0, rejected=0, max_correction_deg=0.)

    def sync_limits(self):
        """Respect both the session's IK limits and the camera rig calibration."""
        self.bounds = limits(self.profile)
        for side in self.sides:
            solver = self.reference.ik[side]
            lo, hi = (bound[SL[side]][:5] for bound in self.bounds)
            np.maximum(lo, solver.lo, out=lo)
            np.minimum(hi, solver.hi, out=hi)
            if np.any(lo >= hi):
                raise ValueError(f"Unusable {side} calibration")
        self.student.bounds = self.bounds

    def get_action(self, obs):
        state = {s: np.asarray(obs["state"][s + "_arm"]) for s in self.sides}
        if self.task == "sort":
            self.reference.check_separation(state)
        raw = self.reference.get_action(obs)[0]
        ref = project(raw, self.bounds)
        if self.task != "sort":
            ref[:6] = raw[:6]  # inactive arm simply holds
        prior, self.previous = self.previous, ref.copy()
        if not np.isfinite(ref).all():
            raise RuntimeError("Invalid visual reference")
        if prior is None:
            self.student.record_override(ref)
            return ref[None]
        active = [s for s in self.sides if np.max(np.abs(ref[SL[s]][:5] - prior[SL[s]][:5])) > 1e-6]
        if len(active) > 1:
            raise RuntimeError("Concurrent Sort commands are disabled")
        if not active:
            self.student.record_override(ref)
            return ref[None]
        side = active[0]
        sl = SL[side]
        self.diagnostics["moving"] += 1
        # Query once per fresh observation, never execute a cached open-loop
        # chunk across a grasp or a handover.
        # Only the actual hybrid output, not a discarded BC chunk, becomes
        # the reference for the following step.
        proposal = self.student.predict_chunk(obs)[0, sl][:5]
        self.diagnostics["queries"] += 1
        aim = ref[sl][:5]
        increment = aim - prior[sl][:5]
        direction = proposal - state[side][:5]
        lo, hi = (bound[sl][:5] for bound in self.bounds)
        if not np.isfinite(proposal).all():
            raise RuntimeError("Non-finite learned command")
        # BC only contributes on joints moving in the correct direction.
        # Reject pushing into a limit, stationary joints and large disagreements.
        accept = ((proposal > lo) & (proposal < hi) & (direction * increment > 0.)
                  & (np.abs(proposal - aim) < np.deg2rad(6.)))
        corridor = np.minimum(0.35 * np.abs(increment), np.deg2rad(0.65))
        correction = np.where(accept, np.clip(.30 * (proposal - aim), -corridor, corridor), 0.)
        out = ref.copy()
        out[sl][:5] = np.clip(aim + correction, lo, hi)
        mag = float(np.rad2deg(np.abs(correction).max()))
        if mag > 1e-4:
            self.diagnostics["assisted"] += 1
        else:
            self.diagnostics["rejected"] += 1
        self.diagnostics["max_correction_deg"] = max(self.diagnostics["max_correction_deg"], mag)
        if self.task == "sort":
            self.reference.check_separation({s: out[SL[s]] for s in self.sides})
        self.student.record_override(out)
        return out[None]
