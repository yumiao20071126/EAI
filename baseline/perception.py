"""Front / wrist camera perception for the rule-based visual-IK baseline.

Pipeline (front camera):
  1. HSV + chromaticity colour segmentation of the red / green cube (morphology, connected components,
     plausibility checks -> reject robot parts / tape / noise).
  2. Undistort the blob contour with the handout intrinsics K / dist (cv2.undistortPointsIter).
  3. Back-project every contour point to the horizontal plane of the cube top face (z = cube size) using the
     NOMINAL camera extrinsics.  The resulting planar polygon is the cube silhouette seen from the camera centre.
  4. Yaw = orientation of the minimum-area rectangle of that polygon (all silhouette edges are parallel to the
     cube edges because the bottom square projects onto the top plane by a homothety about the camera nadir).
  5. Centre = model fit: the silhouette of a cube resting on the table (top square  U  bottom square scaled about
     the nadir) is predicted for the current estimate and the estimate is shifted until the predicted and
     measured silhouette extents along the cube axes agree; the edge farthest from the nadir (always a top-face
     edge, independent of how well the darker side faces were segmented) is weighted most.
No simulator object state is used anywhere in this module.
"""
from __future__ import annotations

import dataclasses

import cv2
import numpy as np

# Handout front-camera intrinsics (track1_realworld_details.pdf, scripts/distort.py)
K_FRONT = np.array([[570.21740069, 0.0, 327.45975405], [0.0, 570.1797441, 260.83642155], [0.0, 0.0, 1.0]])
DIST_FRONT = np.array([-0.735413911, 0.949258417, 0.000189059234, -0.00200351391, -0.864150312])
CUBE_SIZE = 0.03  # nominal cube edge (m); true size unknown to the controller (2.8-3.2 cm under perturbation)

_UNDIST_CRIT = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-10)


# ----------------------------------------------------------------------------------------------- camera
class Camera:
    """Pinhole (+ optional OpenCV distortion) camera with pose T_world_cam (OpenCV axes: x right, y down, z fwd)."""

    def __init__(self, K, dist, T_world_cam, width=640, height=480):
        self.K = np.asarray(K, np.float64)
        self.dist = None if dist is None else np.asarray(dist, np.float64).reshape(-1)
        self.T = np.asarray(T_world_cam, np.float64)
        self.R = self.T[:3, :3]
        self.C = self.T[:3, 3]
        self.W, self.H = int(width), int(height)

    def scaled(self, width, height):
        """Same camera for an image resized to (width, height)."""
        sx, sy = width / self.W, height / self.H
        K = self.K.copy()
        K[0] *= sx
        K[1] *= sy
        # pixel-centre convention: u' = (u + 0.5) * s - 0.5
        K[0, 2] = (self.K[0, 2] + 0.5) * sx - 0.5
        K[1, 2] = (self.K[1, 2] + 0.5) * sy - 0.5
        return Camera(K, self.dist, self.T, width, height)

    def normalized(self, uv):
        uv = np.asarray(uv, np.float64).reshape(-1, 1, 2)
        if self.dist is None or not np.any(self.dist):
            n = (uv.reshape(-1, 2) - self.K[:2, 2]) / np.diag(self.K)[:2]
            return n
        return cv2.undistortPointsIter(uv, self.K, self.dist, None, None, _UNDIST_CRIT).reshape(-1, 2)

    def rays_world(self, uv):
        n = self.normalized(uv)
        d = np.c_[n, np.ones(len(n))] @ self.R.T
        return d

    def backproject_plane(self, uv, z):
        """Intersect pixel rays with the horizontal plane z = z. Returns (N,3) world points (nan if behind)."""
        d = self.rays_world(uv)
        lam = (z - self.C[2]) / d[:, 2]
        P = self.C[None, :] + lam[:, None] * d
        P[lam <= 0] = np.nan
        return P

    def project(self, Xw):
        Xw = np.asarray(Xw, np.float64).reshape(-1, 3)
        Tcw = np.linalg.inv(self.T)
        Xc = Xw @ Tcw[:3, :3].T + Tcw[:3, 3]
        rvec, _ = cv2.Rodrigues(np.eye(3))
        pts, _ = cv2.projectPoints(Xc.reshape(-1, 1, 3), rvec, np.zeros(3),
                                   self.K, self.dist if self.dist is not None else np.zeros(5))
        return pts.reshape(-1, 2), Xc[:, 2]


# ----------------------------------------------------------------------------------------------- colour
@dataclasses.dataclass
class ColorThresh:
    # OpenCV HSV: H in [0,180), S,V in [0,255]
    hue_ranges: tuple
    s_min: int = 90
    v_min: int = 45
    dom_min: int = 40  # dominance of the defining channel over the other two (uint8 units)


RED = ColorThresh(hue_ranges=((0, 12), (165, 180)), s_min=90, v_min=45, dom_min=45)
GREEN = ColorThresh(hue_ranges=((38, 95),), s_min=80, v_min=30, dom_min=25)
COLORS = {"red": RED, "green": GREEN}


def color_mask(img_rgb: np.ndarray, color: str) -> np.ndarray:
    th = COLORS[color]
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    m = np.zeros(h.shape, bool)
    for lo, hi in th.hue_ranges:
        m |= (h >= lo) & (h < hi)
    m &= (s >= th.s_min) & (v >= th.v_min)
    rgb = img_rgb.astype(np.int16)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    if color == "red":
        m &= (r - np.maximum(g, b)) >= th.dom_min
    else:
        m &= (g - np.maximum(r, b)) >= th.dom_min
    m = m.astype(np.uint8)
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k3)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k3)
    return m


@dataclasses.dataclass
class Blob:
    contour: np.ndarray  # (N,2) pixel coords (outer contour)
    area_px: float
    centroid_px: np.ndarray
    mask: np.ndarray  # component mask


def find_blobs(mask: np.ndarray, min_area_px: float = 12) -> list[Blob]:
    n, lab, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
    blobs = []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < min_area_px:
            continue
        comp = (lab == i).astype(np.uint8)
        cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cnt = max(cnts, key=cv2.contourArea).reshape(-1, 2)
        blobs.append(Blob(cnt.astype(np.float64), float(stats[i, cv2.CC_STAT_AREA]), cents[i], comp))
    blobs.sort(key=lambda b: -b.area_px)
    return blobs


def contour_px_boundary(cnt: np.ndarray) -> np.ndarray:
    """Pixel-centre contour -> points on the pixel boundary (expand by half a pixel away from the centroid).

    findContours returns centres of boundary pixels; the true silhouette edge is ~0.5 px further out.
    """
    c = cnt.mean(0)
    d = cnt - c
    n = np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
    return cnt + 0.5 * d / n


# ----------------------------------------------------------------------------------------------- cube pose
@dataclasses.dataclass
class CubeEstimate:
    xy: np.ndarray  # world xy of cube centre
    yaw: float  # radians, in [-pi/4, pi/4)
    area_m2: float  # silhouette area in the top plane
    rect_wh: tuple
    n_px: float
    ok: bool
    reason: str = ""
    poly: np.ndarray | None = None


def wrap_quarter(a):
    """Wrap an angle to [-pi/4, pi/4) (cube yaw symmetry)."""
    return (a + np.pi / 4) % (np.pi / 2) - np.pi / 4


def _rot2(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])


def predicted_extents(cxy, yaw, s, C, z_top):
    """Silhouette extents (in the cube frame, relative to cube centre) of a cube resting on z=0, as seen from
    camera centre C, projected onto the plane z=z_top.  Returns (umin, umax, vmin, vmax)."""
    R = _rot2(yaw)
    half = s / 2
    loc = np.array([[-half, -half], [half, -half], [half, half], [-half, half]])
    top = cxy + loc @ R.T
    f = (C[2] - z_top) / (C[2] - 0.0)  # bottom points (z=0) projected onto z_top
    bot = C[:2] + (top - C[:2]) * f
    pts = np.vstack([top, bot]) - cxy
    uv = pts @ R  # world -> cube frame
    return uv[:, 0].min(), uv[:, 0].max(), uv[:, 1].min(), uv[:, 1].max()


def estimate_cube_from_contour(cam: Camera, contour_px: np.ndarray, cube_size: float = CUBE_SIZE,
                               table_z: float = 0.0, n_iter: int = 4, far_weight: float = 4.0) -> CubeEstimate:
    z_top = table_z + cube_size
    pts = contour_px_boundary(contour_px)
    P = cam.backproject_plane(pts, z_top)
    P = P[np.isfinite(P).all(1)]
    if len(P) < 5:
        return CubeEstimate(np.full(2, np.nan), 0.0, 0.0, (0, 0), 0, False, "backprojection failed")
    poly = P[:, :2].astype(np.float32)
    hull = cv2.convexHull(poly).reshape(-1, 2).astype(np.float64)
    area = float(cv2.contourArea(hull.astype(np.float32)))
    (rcx, rcy), (rw, rh), ang = cv2.minAreaRect(hull.astype(np.float32))
    yaw = wrap_quarter(np.radians(ang))
    R = _rot2(yaw)
    # measured extents in cube frame
    cxy = np.array([rcx, rcy], np.float64)
    C = cam.C
    for _ in range(n_iter):
        uv = (hull - cxy) @ R
        mu = np.array([uv[:, 0].min(), uv[:, 0].max(), uv[:, 1].min(), uv[:, 1].max()])
        pu = np.array(predicted_extents(cxy, yaw, cube_size, C, z_top))
        # which side is far from the nadir along each cube axis
        nad = (C[:2] - cxy) @ R  # nadir in cube frame
        delta = np.zeros(2)
        for k in range(2):
            lo_i, hi_i = 2 * k, 2 * k + 1
            w_lo = far_weight if nad[k] > 0 else 1.0  # nadir on + side -> lo edge is far edge (top face)
            w_hi = far_weight if nad[k] < 0 else 1.0
            d_lo = mu[lo_i] - pu[lo_i]
            d_hi = mu[hi_i] - pu[hi_i]
            delta[k] = (w_lo * d_lo + w_hi * d_hi) / (w_lo + w_hi)
        cxy = cxy + R @ delta
    return CubeEstimate(cxy, float(yaw), area, (float(rw), float(rh)), len(contour_px), True, "", hull)


def detect_cubes(img_rgb: np.ndarray, cam: Camera, colors=("red", "green"), cube_size: float = CUBE_SIZE,
                 xy_bounds=((-0.05, 0.45), (-0.05, 0.70)), exclude_xy=None) -> dict:
    """Detect each requested cube colour in a full-resolution (or scaled) image.

    exclude_xy: optional callable(xy)->bool marking world regions to ignore (e.g. occupied by the robot).
    Returns {color: CubeEstimate or None}.
    """
    out = {}
    s2 = cube_size ** 2
    for col in colors:
        mask = color_mask(img_rgb, col)
        best, best_score = None, -1
        for b in find_blobs(mask, min_area_px=max(6, 0.00004 * img_rgb.shape[0] * img_rgb.shape[1])):
            est = estimate_cube_from_contour(cam, b.contour, cube_size)
            if not est.ok:
                continue
            x, y = est.xy
            if not (xy_bounds[0][0] < x < xy_bounds[0][1] and xy_bounds[1][0] < y < xy_bounds[1][1]):
                continue
            if exclude_xy is not None and exclude_xy(est.xy):
                continue
            # plausible silhouette size: between ~0.35 s^2 (partly occluded) and ~3 s^2
            if not (0.35 * s2 < est.area_m2 < 3.0 * s2):
                continue
            score = b.area_px
            if score > best_score:
                best, best_score = est, score
                best.n_px = b.area_px
        out[col] = best
    return out
