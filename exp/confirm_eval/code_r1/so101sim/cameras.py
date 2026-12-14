"""Front-camera distortion pipeline (same math as reference scripts/distort.py, with cached maps).

The reference renders a pinhole image with the 'optimal new camera matrix' P and then, for every pixel of the
distorted target image, calls cv2.undistortPoints(K, dist, P) to find where to sample the pinhole image.
We do exactly the same per-pixel undistortPoints call (identical rays, including the non-invertible outer ring
where the 5-iteration solver does not converge), but sample from a square-pixel pinhole render whose intrinsics
we choose (MuJoCo cameras have square pixels and a centered principal point). Maps are computed once per output
size and cached. For a downscaled output (e.g. 96x128) the pinhole render is also small (fast).
"""
from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np

from . import layout as L

# Normalized-coordinate box covered by the pinhole render. Valid (invertible) rays of this lens lie within
# |xn| < 0.83, |yn| < 0.55; values outside come from the non-converged outer ring and are clamped (BORDER_REPLICATE),
# as the reference does for rays outside its P image.
XN_MAX = 0.95
YN_MAX = 0.70


def get_distorted_image_reference(undistorted, W, H, mtx, dist):
    """Verbatim copy of scripts/distort.py:get_distorted_image (used for tests/comparison)."""
    image_size = (W, H)
    new_mtx_for_fov, _ = cv2.getOptimalNewCameraMatrix(mtx, dist, image_size, 1.0, image_size)
    new_mtx_for_fov[0, 2] = W / 2
    new_mtx_for_fov[1, 2] = H / 2
    xs = np.arange(W)
    ys = np.arange(H)
    xx, yy = np.meshgrid(xs, ys)
    points = np.stack([xx.ravel(), yy.ravel()], axis=-1).astype(np.float32).reshape(-1, 1, 2)
    undistorted_pts = cv2.undistortPoints(points, cameraMatrix=mtx, distCoeffs=dist, R=None, P=new_mtx_for_fov)
    map_xy = undistorted_pts.reshape(H, W, 2)
    mapx = map_xy[:, :, 0].astype(np.float32)
    mapy = map_xy[:, :, 1].astype(np.float32)
    return cv2.remap(undistorted, mapx, mapy, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


@lru_cache(maxsize=16)
def normalized_rays(out_h: int, out_w: int):
    """Normalized undistorted coordinates (xn, yn) for each pixel of an out_h x out_w distorted image.

    The output image is the real 480x640 camera image rescaled; pixel (i, j) of the output corresponds to the
    full-resolution coordinate ((j+0.5)*640/out_w - 0.5, (i+0.5)*480/out_h - 0.5).
    """
    sx = L.FRONT_W / out_w
    sy = L.FRONT_H / out_h
    xs = (np.arange(out_w) + 0.5) * sx - 0.5
    ys = (np.arange(out_h) + 0.5) * sy - 0.5
    xx, yy = np.meshgrid(xs, ys)
    pts = np.stack([xx.ravel(), yy.ravel()], -1).astype(np.float32).reshape(-1, 1, 2)
    n = cv2.undistortPoints(pts, cameraMatrix=L.FRONT_K, distCoeffs=L.FRONT_DIST).reshape(out_h, out_w, 2)
    return n.astype(np.float64)


class FrontRig:
    """Pinhole render spec + cached remap maps for one output resolution."""

    def __init__(self, out_h: int, out_w: int, supersample: float | None = None):
        self.out_h, self.out_w = out_h, out_w
        f_out = L.FRONT_K[0, 0] * out_w / L.FRONT_W
        if supersample is None:
            supersample = 1.0 if out_w <= 256 else 0.6
        f = f_out * supersample
        self.render_w = int(np.ceil(2 * XN_MAX * f / 2) * 2)
        self.render_h = int(np.ceil(2 * YN_MAX * f / 2) * 2)
        # MuJoCo: tan(fovy/2) = (H/2) / f
        self.f = f
        self.fovy_deg = float(np.degrees(2 * np.arctan((self.render_h / 2) / f)))
        n = normalized_rays(out_h, out_w)
        cx = (self.render_w - 1) / 2.0
        cy = (self.render_h - 1) / 2.0
        mapx = (n[..., 0] * f + cx).astype(np.float32)
        mapy = (n[..., 1] * f + cy).astype(np.float32)
        self.map1, self.map2 = cv2.convertMaps(mapx, mapy, cv2.CV_16SC2)

    def distort(self, pinhole_img: np.ndarray) -> np.ndarray:
        return cv2.remap(pinhole_img, self.map1, self.map2, interpolation=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)


_RIGS: dict = {}


def front_rig(out_h: int, out_w: int) -> FrontRig:
    key = (out_h, out_w)
    if key not in _RIGS:
        _RIGS[key] = FrontRig(out_h, out_w)
    return _RIGS[key]


def scaled_front_K(out_h: int, out_w: int) -> np.ndarray:
    """Intrinsics of the (distorted) front image at a reduced resolution (pixel-center-consistent scaling)."""
    sx = out_w / L.FRONT_W
    sy = out_h / L.FRONT_H
    K = L.FRONT_K.copy()
    K[0, 0] *= sx
    K[1, 1] *= sy
    K[0, 2] = (K[0, 2] + 0.5) * sx - 0.5
    K[1, 2] = (K[1, 2] + 0.5) * sy - 0.5
    return K
