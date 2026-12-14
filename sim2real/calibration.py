"""Coordinate transforms. Console positions are degrees + percent, IK is in radians."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from baseline.calib import calibration_from_layout
from baseline.kinematics import make_T, rpy_to_R
from baseline.policy import Calibration

# The follower bus constrains the normalized jaw to [0,100] even though the
# course adapter itself also accepts negative percentages.
LOW = np.array([-110., -100., -97., -95., -158., 0.])
HIGH = np.array([110., 100., 97., 95., 163., 100.])
JAW_RAD = np.array([-0.15, 0.19, 0.90])  # IK close, 3 cm cube held, approach
PARK_RAD = np.array([0., -1.44, 0.60, 1.48, 0.])


def vector(value, size, name):
    a = np.asarray(value, dtype=float)
    if a.shape != (size,) or not np.isfinite(a).all():
        raise ValueError(f"{name} must contain {size} finite numbers")
    return a


@dataclass(frozen=True)
class Arm:
    offset: np.ndarray
    gripper: np.ndarray
    wrist: np.ndarray
    rotate_wrist_180: bool

    def to_ik(self, q):
        q = vector(q, 6, "arm state")
        return np.r_[np.deg2rad(q[:5] + self.offset), np.interp(q[5], self.gripper, JAW_RAD)]

    def to_console(self, q):
        q = vector(q, 6, "IK target")
        return np.r_[np.rad2deg(q[:5]) - self.offset, np.interp(q[5], JAW_RAD, self.gripper)]


@dataclass(frozen=True)
class Profile:
    scene: Calibration
    arms: dict[str, Arm]
    auto_register: bool


def load_profile(path=None) -> Profile:
    path = path or os.environ.get("TRACK1_IK_CONFIG") or Path(__file__).with_name("calibration.json")
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    scene = calibration_from_layout()
    if set(data) != {"left", "right", "auto_register"} or type(data["auto_register"]) is not bool:
        raise ValueError("Expected left, right and boolean auto_register in calibration")
    arms = {}
    for side in ("left", "right"):
        cfg = data[side]
        offset = vector(cfg["urdf_offset_deg"], 5, "urdf_offset_deg")
        jaw = vector(cfg["gripper_pct"], 3, "gripper_pct")
        if not (0 <= jaw[0] < jaw[1] < jaw[2] <= 100):
            raise ValueError("gripper_pct must increase from closed through held to open")
        shift = vector(cfg["base_shift_mm"], 3, "base_shift_mm")
        rpy = vector(cfg["wrist_rpy_deg"], 3, "wrist_rpy_deg")
        mount = vector(cfg["wrist_shift_mm"], 3, "wrist_shift_mm")
        if max(abs(offset)) > 20 or max(abs(shift)) > 50 or max(abs(mount)) > 20 or max(abs(rpy)) > 30:
            raise ValueError("Unexpected calibration magnitude, check degrees and millimetres")
        scene.base_T[side][:3, 3] += shift / 1000
        wrist = scene.wrist_T_link_cam @ make_T(rpy_to_R(*np.deg2rad(rpy)), mount / 1000)
        if type(cfg["rotate_wrist_180"]) is not bool:
            raise ValueError("rotate_wrist_180 must be boolean")
        arms[side] = Arm(offset, jaw, wrist, cfg["rotate_wrist_180"])
    return Profile(scene, arms, data["auto_register"])
