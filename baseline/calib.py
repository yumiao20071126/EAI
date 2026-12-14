"""Nominal calibration of the baseline controller, taken from the scene layout (what a real engineer measures):
front-camera intrinsics (handout), nominal front-camera pose, robot base placement, wrist-camera mount (URDF),
box regions. Nothing here depends on the per-episode perturbation."""
import math
import sys
from pathlib import Path

import numpy as np

if not __package__:  # Legacy scripts run directly from baseline/.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from kinematics import make_T
    from policy import R_SAPIEN_CV, Calibration
else:
    from .kinematics import make_T
    from .policy import R_SAPIEN_CV, Calibration
from so101sim import layout as L


def calibration_from_layout() -> Calibration:
    fy = 240.0 / math.tan(math.radians(L.WRIST_FOVY_DEG) / 2)
    wrist_K = np.array([[fy, 0, 319.5], [0, fy, 239.5], [0, 0, 1.0]])
    return Calibration(
        front_K=np.asarray(L.FRONT_K, float), front_dist=np.asarray(L.FRONT_DIST, float),
        front_T=make_T(np.asarray(L.FRONT_R_WORLD_CV, float), np.asarray(L.FRONT_CAM_POS, float)),
        base_T={a: make_T(None, np.asarray(L.ROBOT_BASE[a], float)) for a in ("left", "right")},
        wrist_K=wrist_K, wrist_T_link_cam=make_T(R_SAPIEN_CV, None), boxes=dict(L.BOXES),
        front_wh=(L.FRONT_W, L.FRONT_H), wrist_wh=(640, 480))
