"""Visual IK for the course rig. Runs one arm at a time, using observations only."""
from __future__ import annotations

import logging

import numpy as np

from baseline.policy import ARMS, CUBE_SIZE, Params, VisualIKPolicy
from so101sim.layout import in_box

from .board import register_board
from .calibration import HIGH, LOW, PARK_RAD, Profile

LOG = logging.getLogger(__name__)


class ConsoleIK(VisualIKPolicy):
    def __init__(self, task: str, profile: Profile):
        self.profile = profile
        super().__init__(task, profile.scene, Params(max_attempts=2, wrist_max_dev=0.025))
        for arm, solver in self.ik.items():
            # Keep the IK solver inside both the URDF and course command ranges.
            offset = profile.arms[arm].offset
            solver.lo = np.maximum(solver.lo, np.deg2rad(LOW[:5] + offset))
            solver.hi = np.minimum(solver.hi, np.deg2rad(HIGH[:5] + offset))
            if np.any(PARK_RAD < solver.lo) or np.any(PARK_RAD > solver.hi):
                raise ValueError(f"Parking pose outside calibrated limits on {arm}")

    def _note(self, msg):
        super()._note(msg)
        LOG.info("%s step %d %s", self.task, self.t, msg)

    def _refine(self, arm, *args, **kwargs):
        # Both the look-at solver and wrist backprojection need this arm's mount.
        self.cal.wrist_T_link_cam = self.profile.arms[arm].wrist
        return (yield from super()._refine(arm, *args, **kwargs))

    def _script(self):
        yield self.cmd.copy()  # also the only action consumed by a console readiness check
        colors = ("red",) if self.task == "lift" else ("red", "green")
        box = "middle" if self.task == "sort" else "right"
        nominal = self.front
        # Exposure often saturates the first few frames. Do not move on a blind estimate.
        for _ in range(25):
            if self.profile.auto_register:
                try:
                    reg = register_board(self.obs["images"]["front"], nominal)
                except ValueError as error:
                    self.diag["board_error"] = str(error)
                    yield self.cmd.copy()
                    continue
                self.front = reg.camera
                self.diag["board"] = {"rms_mm": reg.rms_mm, "scale": reg.scale, "yaw_deg": reg.yaw_deg}
                self.diag.pop("board_error", None)
            det = self._front_detect(colors)
            if all(e is not None and in_box(e.xy, box, margin=-0.025) for e in det.values()):
                break
            yield self.cmd.copy()
        else:
            LOG.warning("Holding start pose: %s", self.diag.get("board_error", "check cubes and front camera"))
            return

        # The console starts near the tabletop. Park above it before sweeping laterally.
        for arm in (("right", "left") if self.task == "sort" else ("right",)):
            self.home[arm][:5] = PARK_RAD
            self._note(f"{arm}: park")
            yield from self._go_home(arm, speed=1.0)
            yield from self._settle(arm)
            self._require_parked(arm)
        yield from super()._script()

    def _require_parked(self, arm):
        if np.max(np.abs(self._q(arm)[:5] - PARK_RAD)) > np.deg2rad(4):
            raise RuntimeError(f"{arm} did not reach park, stop and check tracking")

    def _place_stack(self, *args, **kwargs):
        if not (yield from super()._place_stack(*args, **kwargs)):
            raise RuntimeError("No valid stacking approach, holding grasp")
        return True

    def _task_sort(self):
        # No concurrent motion. Take a fresh front observation after the right
        # arm has withdrawn, since it may have displaced or covered the green cube.
        for arm, color, other in (("right", "red", "green"), ("left", "green", "red")):
            inactive = "left" if arm == "right" else "right"
            self._require_parked(inactive)
            box = self.cal.boxes[arm]
            center = np.mean(np.reshape(box, (2, 2)), axis=1)
            avoid = None
            for attempt in range(self.p.max_attempts):
                det = yield from self._detect_initial((color, other))
                est = det[color]
                if est is None or not in_box(est.xy, "middle", margin=-0.025):
                    LOG.warning("Sort paused: %s unavailable in the shared area", color)
                    return
                self.diag["attempts"][arm] = attempt + 1
                other_xy = None if det[other] is None else det[other].xy
                pick = yield from self._pick(arm, color, est, other_xy, avoid_c=avoid)
                if pick["ok"]:
                    z = CUBE_SIZE / 2 + self.p.place_clear + 0.004
                    if not (yield from self._place(arm, np.r_[center, z], carry_h=self.p.lift_h)):
                        raise RuntimeError(f"No place IK for {color}, holding grasp")
                    yield from self._go_home(arm)
                    yield from self._settle(arm)
                    self._require_parked(arm)
                    self._note(f"{arm}: withdrew")
                    break
                avoid = pick.get("c")
                yield from self._release_and_clear(arm)
            else:
                LOG.warning("Sort paused after failed %s grasp", color)
                return

    def check_separation(self, state):
        """Coarse FK guard in addition to serialization. Not a mesh collision test."""
        points = []
        for arm in ARMS:
            fk = self.kin.fk_all(state[arm][:5], self.cal.base_T[arm])
            tool = fk["gripper_link"]
            points.append(np.array([fk["lower_arm_link"][:3, 3], fk["wrist_link"][:3, 3],
                                    tool[:3, 3], tool[:3, 3] - 0.096 * tool[:3, 2]]))
        dist = float(np.linalg.norm(points[0][:, None] - points[1], axis=2).min())
        self.diag["min_fk_m"] = min(dist, self.diag.get("min_fk_m", float("inf")))
        if dist < 0.085:
            raise RuntimeError("Sort arm landmarks too close, stop and inspect the scene")
