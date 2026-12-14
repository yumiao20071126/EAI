"""Course observation and target adapter, independent of robot I/O and MuJoCo."""
from __future__ import annotations

from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
import re
import sys

import numpy as np

from baseline.policy import HZ, SL
from baseline.kinematics import ARM_JOINTS
from .calibration import HIGH, LOW, PARK_RAD, load_profile, vector
from .board import register_board
from .controller import ConsoleIK

LOG = logging.getLogger(__name__)
# Per 30 Hz callback, in degrees and jaw percentage points. Never catch up
# multiple ticks after slow IK, and never feed a stale multi-action chunk.
MAX_STEP = np.array([3., 3., 3., 3., 3., 3.])
RATE = 30


@dataclass(frozen=True)
class DummyPolicyConfig:
    policy_type: str = "single_arm"
    calibration: str | None = None
    strategy: str | None = None
    checkpoint_dir: str | None = None

    def __post_init__(self):
        if self.policy_type not in ("single_arm", "dual_arm"):
            raise ValueError("Expected single_arm or dual_arm")


def infer_task(prompt):
    words = set(re.findall(r"[a-z]+", str(prompt).lower()))
    tasks = words.intersection({"lift", "stack", "sort"})
    if not tasks and {"red", "green", "right", "left", "box"} <= words:
        return "sort"  # the simulator's longer Sort prompt
    if len(tasks) != 1:
        raise ValueError(f"Unrecognized or ambiguous Track 1 prompt: {prompt!r}")
    return tasks.pop()


class DummyPolicy:
    def __init__(self, config: DummyPolicyConfig):
        self.config = config
        self.dual = config.policy_type == "dual_arm"
        self.sides = ("left", "right") if self.dual else ("right",)
        self.reset()

    def reset(self, **kwargs):
        self.profile = load_profile(self.config.calibration)
        self.controller = None
        self.strategy = self.config.strategy or os.environ.get("TRACK1_POLICY", "ik")
        if self.strategy not in ("ik", "hybrid"):
            raise ValueError("TRACK1_POLICY must be ik or hybrid")
        self.policy = None
        self.last = self.pending = None
        self.start = self.end = None
        self.previous_keyframe = None
        self.phase = RATE
        self.ticks = self.lag = 0
        self.fault = None
        self.preview = os.environ.get("TRACK1_IK_PREVIEW") == "1"
        self.normalized = False
        self.scales = None

    def enable_normalized(self):
        """V2 calls this after reset and before providing per-follower spans."""
        if self.ticks:
            raise RuntimeError("Changing joint units requires reset")
        self.normalized = True

    def set_normalized_scales(self, scales):
        if not self.normalized or self.ticks:
            raise RuntimeError("Set normalized units before the first observation")
        values = np.stack([vector(scales[s + "_arm"], 6, "degrees per unit") for s in self.sides])
        if np.any(values <= 0) or np.any(values[:, :5] > 1.800001) or np.any(values[:, 5] != 1):
            raise ValueError("Invalid calibrated joint scales")
        self.scales = values

    def _lift_scale(self):
        # In the 14 Dec v2 release, only Stack and Sort receive the scale hook.
        if "--simulate" in sys.argv:
            from console_simulation import SIMULATED_SPANS
            spans = SIMULATED_SPANS["right_arm"]
        elif os.environ.get("TRACK1_LIFT_CALIBRATION"):
            saved = json.loads(Path(os.environ["TRACK1_LIFT_CALIBRATION"]).read_text())
            spans = [saved[j]["range_max"] - saved[j]["range_min"] for j in ARM_JOINTS]
        else:
            raise ValueError("Lift needs TRACK1_LIFT_CALIBRATION pointing to the right follower JSON "
                             "or --no-normalized. Console v2 does not forward Lift calibration.")
        self.set_normalized_scales({"right_arm": np.r_[np.asarray(spans) * (360 / 4095 / 200), 1.]})

    def _preview(self, obs):
        # A console check only asks for one prediction. Print enough information
        # to compare the physical setup and the camera axes before a live run.
        ik = self.controller
        front = ik.front
        try:
            if self.profile.auto_register:
                reg = register_board(obs["images"]["front"], front)
                ik.front = reg.camera
                print(f"Board RMS {reg.rms_mm:.1f} mm, scale {reg.scale:.3f}, yaw {reg.yaw_deg:.2f} deg")
            ik.obs = obs
            colors = ("red",) if ik.task == "lift" else ("red", "green")
            poses = ik._front_detect(colors)
            for color, obj in poses.items():
                xy = "missing" if obj is None else str((obj.xy * 1000).round(1))
                print(f"Preview {color} xy mm {xy}", flush=True)
            if not all(poses.values()):
                raise ValueError("missing cube")
        finally:
            ik.front = front

    def _observation(self, observation):
        state, images = observation["state"], observation["images"]
        measured = []
        ik = {"left_arm": np.r_[PARK_RAD, 0.]}
        rgb = {"front": images["front"]}
        for side in self.sides:
            key = side + "_arm"
            value = state.get(key)
            if value is None and not self.dual:
                value = state.get("arm")
            q = vector(value, 6, key)
            if self.normalized:
                if np.any(np.abs(q[:5]) > 100.001):
                    raise ValueError("Invalid normalized observation")
                q = q * self.scales[len(measured)]
            if np.any(q < LOW - 3) or np.any(q > HIGH + 3):
                raise ValueError(f"{key} outside console range, check units")
            measured.append(q)
            ik[key] = self.profile.arms[side].to_ik(q)
            wrist = side + "_wrist"
            rgb[wrist] = images[wrist] if self.dual or wrist in images else images["wrist"]
        for name, image in rgb.items():
            if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.shape != (480, 640, 3):
                raise ValueError(f"{name}: expected RGB uint8 (480, 640, 3)")
        for side in self.sides:
            if self.profile.arms[side].rotate_wrist_180:
                key = side + "_wrist"
                rgb[key] = rgb[key][::-1, ::-1]
        return np.stack(measured), {"images": rgb, "state": ik, "prompt": observation["prompt"]}

    def _build_policy(self, task):
        if self.strategy == "ik":
            self.controller = ConsoleIK(task, self.profile)
            self.policy = self.controller
            return
        # The standard IK path remains free of PyTorch and checkpoints.
        directory = self.config.checkpoint_dir or os.environ.get("TRACK1_CKPT_DIR")
        if not directory:
            raise ValueError("Hybrid requires TRACK1_CKPT_DIR/<task>/ckpt_last.pt")
        path = Path(directory).expanduser() / task / "ckpt_last.pt"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {task} checkpoint: {path}")
        from learn.policy import LearnedPolicy
        from learn.common import DEFAULT_CAMERAS
        from .guided import GuidedPolicy
        student = LearnedPolicy(str(path), task=task, n_exec=1, device="cpu", num_threads=1)
        if student.meta.get("task", task) != task or student.cameras != DEFAULT_CAMERAS[task]:
            raise ValueError(f"Checkpoint does not match the task or camera order of {task}")
        self.policy = GuidedPolicy(task, student, profile=self.profile)
        self.controller = self.policy.reference

    def _next(self, obs):
        # 20 Hz keyframes resampled at 30 Hz. Integer phase avoids drift.
        self.phase += int(HZ)
        if self.phase > RATE:
            self.phase -= RATE
            self.start = self.end
            target = self.policy.get_action(obs)[0]
            keyframe = np.stack([target[SL[s]] for s in self.sides])
            converted = np.stack([self.profile.arms[s].to_console(q) for s, q in zip(self.sides, keyframe)])
            # Preserve the actual hold target even if feedback lies outside the
            # calibrated jaw anchors. In particular a blind scan must never move.
            if self.previous_keyframe is None:
                self.end = self.start.copy()
            else:
                self.end = np.where(keyframe == self.previous_keyframe, self.start, converted)
            self.previous_keyframe = keyframe
            if np.any(self.end < LOW - 0.001) or np.any(self.end > HIGH + 0.001):
                raise RuntimeError("IK produced an unreachable console target")
        return self.start + (self.end - self.start) * (self.phase / RATE)

    def _step(self, observation):
        task = infer_task(observation["prompt"])
        if (task == "sort") != self.dual:
            raise ValueError(f"{task} does not match {self.config.policy_type}")
        if self.normalized and self.scales is None:
            if task != "lift":
                raise ValueError("Missing per-follower normalized scales")
            self._lift_scale()
        measured, obs = self._observation(observation)
        if self.controller is None:
            self._build_policy(task)
            if self.normalized:
                for side, scale in zip(self.sides, self.scales):
                    solver = self.controller.ik[side]
                    offset = self.profile.arms[side].offset
                    solver.lo = np.maximum(solver.lo, np.deg2rad(-100 * scale[:5] + offset))
                    solver.hi = np.minimum(solver.hi, np.deg2rad(100 * scale[:5] + offset))
                    if np.any(PARK_RAD < solver.lo) or np.any(PARK_RAD > solver.hi):
                        raise ValueError("Park outside follower calibration range")
            if self.strategy == "hybrid":
                self.policy.sync_limits()
            self.last = np.clip(measured, LOW, HIGH)
            self.end = self.last.copy()
        elif self.controller.task != task:
            raise ValueError("Task changed without reset")
        if self.dual:
            self.controller.check_separation({s: obs["state"][s + "_arm"] for s in self.sides})

        self.ticks += 1
        if self.preview:
            if self.ticks == 1:
                self._preview(obs)
            return self.last
        if self.ticks > RATE * 45:
            if self.ticks == RATE * 45 + 1:
                LOG.warning("IK step budget exhausted, maintaining last targets")
            return self.last
        # Jaw feedback may legitimately lag while a cube is held.
        error = np.max(np.abs(measured[:, :5] - self.last[:, :5]))
        if error > 12:
            self.lag += 1
            if self.lag >= 15:
                raise RuntimeError("Follower tracking stalled, reset required")
            return self.last
        self.lag = 0
        if self.pending is None:
            self.pending = self._next(obs)
        delta = self.pending - self.last
        divisor = max(1., float(np.max(np.abs(delta) / MAX_STEP)))
        command = self.last + delta / divisor
        if divisor == 1.:
            self.pending = None
        if not np.isfinite(command).all():
            raise RuntimeError("Non-finite target")
        if self.dual:
            self.controller.check_separation({s: self.profile.arms[s].to_ik(q)
                                              for s, q in zip(self.sides, command)})
        self.last = np.clip(command, LOW, HIGH)
        return self.last

    def get_actions(self, observation):
        if self.fault is not None:
            raise RuntimeError(f"Policy stopped, reset required: {self.fault}")
        try:
            target = self._step(observation)
            if self.normalized:
                target = target / self.scales
                if np.any(np.abs(target[:, :5]) > 100.001):
                    raise RuntimeError("Target outside normalized range")
            return target.astype(np.float32).reshape(1, -1)
        except Exception as error:
            self.fault = str(error)
            raise

    get_action = get_actions
