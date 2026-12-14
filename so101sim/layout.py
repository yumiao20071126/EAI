"""Scene layout constants for the SO-101 dual-arm tabletop (simulation world frame).

WORLD FRAME (right-handed, meters):
  * z up, table top at z = 0.
  * x = distance from the robot-side (front) table edge toward the boxes / far side (same as SPEC).
  * y points to the LEFT when standing behind the robots looking along +x.

SPEC.md describes y as "0 at the board's left edge, increasing to the right". Together with x forward and
z up that frame is LEFT-handed (it is the mirror image of the real scene). The sim therefore uses the
physically correct right-handed frame with  y_sim = -y_SPEC.  Every SPEC/Fig. 2 lateral coordinate is simply
negated: e.g. SPEC left box y in [0.038, 0.204]  ->  sim y in [-0.204, -0.038].
With this convention the rendered front camera matches the real photo `examples/front_camera.png`
(robots at the top of the image, the long tape strip at y_SPEC = 0.6 on the image left).
"""
from __future__ import annotations

import numpy as np

TAPE_W = 0.018          # tape width
TAPE_H = 0.001          # tape (visual) thickness
# Common arm parking pose in URDF radians. Allows reset jitter and the
# wrist's calibration offset without starting against the positive stop.
PARK_RAD = np.array([0., -1.44, 0.60, 1.48, 0.])

# Box inner regions: (xmin, xmax, ymin, ymax) in the SIM frame (y = -y_SPEC).
BOXES = {
    "left":   (0.168, 0.332, -0.204, -0.038),
    "middle": (0.168, 0.332, -0.378, -0.222),
    "right":  (0.168, 0.332, -0.562, -0.396),
}
BOX_CENTERS = {k: np.array([(v[0] + v[1]) / 2, (v[2] + v[3]) / 2, 0.0]) for k, v in BOXES.items()}

# Robot base (base_link origin) positions on the table, sim frame. Both arms face +x.
# Fig. 2: robot footprints are 11 cm wide, centered 6.4+5.5 = 11.9 cm from the left board edge and
# 11.9 cm left of the long tape (y_SPEC = 0.6 - 0.119 = 0.481); i.e. each arm is centered on its outer box.
ROBOT_BASE = {
    "left": np.array([0.022, -0.119, 0.0]),
    "right": np.array([0.022, -0.481, 0.0]),
}

# Front camera optical center (sim frame) and intrinsics (real calibration, 640x480).
FRONT_CAM_POS = np.array([0.26, -0.316, 0.407])
FRONT_K = np.array([[570.21740069, 0.0, 327.45975405],
                    [0.0, 570.1797441, 260.83642155],
                    [0.0, 0.0, 1.0]])
FRONT_DIST = np.array([-0.735413911, 0.949258417, 0.000189059234, -0.00200351391, -0.864150312])
FRONT_W, FRONT_H = 640, 480
# Nominal camera rotation (OpenCV convention, columns = camera axes in world):
#   image right (x_cv) = +y_sim, image down (y_cv) = +x_sim (robots at the top), optical axis (z_cv) = -z.
FRONT_R_WORLD_CV = np.array([[0.0, 1.0, 0.0],
                             [1.0, 0.0, 0.0],
                             [0.0, 0.0, -1.0]])

WRIST_FOVY_DEG = 50.0

CUBE_HALF = 0.015
CUBE_MASS = 0.015
RED_RGBA = (0.85, 0.05, 0.05, 1.0)
GREEN_RGBA = (0.0, 0.6, 0.2, 1.0)
TABLE_RGBA = (0.86, 0.86, 0.84, 1.0)
TAPE_RGBA = (0.03, 0.03, 0.03, 1.0)


def to_sim(xy_spec):
    """Convert SPEC/Fig.2 coordinates (y to the right) into sim coordinates (y to the left)."""
    p = np.array(xy_spec, dtype=float).copy()
    p[1] = -p[1]
    return p


def in_box(p, box: str, margin: float = 0.0) -> bool:
    x0, x1, y0, y1 = BOXES[box]
    return (x0 + margin <= p[0] <= x1 - margin) and (y0 + margin <= p[1] <= y1 - margin)


def tape_segments():
    """List of (cx, cy, half_x, half_y) tape rectangles (sim frame)."""
    segs = []
    # horizontal tapes (along y) closing the boxes at the near/far sides
    y_lo, y_hi = -0.580, -0.020
    for xc in (0.159, 0.341):
        segs.append((xc, (y_lo + y_hi) / 2, TAPE_W / 2, (y_hi - y_lo) / 2))
    # outer vertical tapes of the boxes (x in [0.15, 0.35])
    for yc in (-0.029, -0.571):
        segs.append((0.25, yc, 0.10, TAPE_W / 2))
    # two inner vertical tapes run from the front table edge (x=0) through the boxes (x=0.35)
    for yc in (-0.213, -0.387):
        segs.append((0.175, yc, 0.175, TAPE_W / 2))
    # long tape at y_SPEC in [0.6, 0.618], full board depth
    segs.append((0.30, -0.609, 0.30, TAPE_W / 2))
    return segs
