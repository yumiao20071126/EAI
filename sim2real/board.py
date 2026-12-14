"""Register the front RGB camera from the four inner tape crossings at reset."""
from dataclasses import dataclass

import cv2
import numpy as np

from baseline.perception import Camera
from so101sim import layout


@dataclass(frozen=True)
class Registration:
    camera: Camera
    rms_mm: float
    scale: float
    yaw_deg: float


def _strip(gray, cam, axis, center, along):
    """Fit x(y) or y(x) to the middle of an 18 mm tape in nominal table coordinates."""
    offsets = np.arange(-65, 66) / 1000
    across, length = np.meshgrid(center + offsets, along)
    grid = np.stack((across, length, np.zeros_like(across)), axis=-1)
    if axis == 1:
        grid = grid[..., [1, 0, 2]]
    pixels = cam.project(grid)[0].reshape(*across.shape, 2).astype(np.float32)
    sample = cv2.remap(gray, pixels, None, cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    mask = sample < min(128, 0.55 * np.percentile(sample, 85))
    # Ignore solid occlusions, cube shadows, thin cables and clipped observations.
    rows, columns = np.where(np.diff(np.pad(mask.astype(np.int8), ((0, 0), (1, 1))), axis=1))
    start, stop = columns[::2], columns[1::2]
    mid = (start + stop - 1) / 2
    valid = (stop - start >= 10) & (stop - start <= 27) & (start > 0) & (stop < len(offsets))
    x = along[rows[::2][valid]]
    y = center + (mid[valid] - 65) / 1000
    if len(y) < len(along) * 0.35:
        raise ValueError("too little tape visible")
    # Median slope makes the fit robust to isolated dark cube faces and robot parts.
    dx = x[:, None] - x
    pairs = abs(dx) > np.ptp(along) / 3
    if not pairs.any():
        raise ValueError("insufficient span of tape")
    slope = np.median((y[:, None] - y)[pairs] / dx[pairs])
    residual = y - slope * x
    good = abs(residual - np.median(residual)) < 0.004
    if good.sum() < 0.35 * len(along) or np.ptp(x[good]) < np.ptp(along) / 2:
        raise ValueError("inconsistent tape observations")
    return np.polyfit(x[good], y[good], 1)


def register_board(rgb: np.ndarray, cam: Camera) -> Registration:
    """Estimate in-plane pose and camera height, preserving measured intrinsics and tilt.

    Registration is all-or-nothing. The caller decides whether missing tape permits motion.
    """
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    x0, x1, y0, y1 = layout.BOXES["middle"]
    half = layout.TAPE_W / 2
    xs, ys = (x0 - half, x1 + half), (y0 - half, y1 + half)
    lines_x = [_strip(gray, cam, 0, x, np.linspace(-0.49, -0.12, 85)) for x in xs]
    lines_y = [_strip(gray, cam, 1, y, np.linspace(0.182, 0.299, 61)) for y in ys]
    observed, expected = [], []
    for x, (a, b) in zip(xs, lines_x):
        for y, (c, d) in zip(ys, lines_y):
            if max(abs(a), abs(c)) > 0.20:
                raise ValueError("tape orientation outside expected range")
            observed.append(np.linalg.solve([[1, -a], [-c, 1]], [b, d]))
            expected.append((x, y))

    src, dst = np.array(observed), np.array(expected)
    u, v = src - src.mean(0), dst - dst.mean(0)
    left, singular, right = np.linalg.svd(v.T @ u)
    rotation = left @ right
    scale = singular.sum() / (u * u).sum()
    shift = dst.mean(0) - scale * rotation @ src.mean(0)
    predicted = scale * src @ rotation.T + shift
    rms = 1000 * np.sqrt(np.mean(np.sum((dst - predicted) ** 2, axis=1)))
    yaw = np.rad2deg(np.arctan2(rotation[1, 0], rotation[0, 0]))
    if not (0.86 <= scale <= 1.14 and rms < 7 and abs(yaw) <= 9 and np.linalg.det(rotation) > 0):
        raise ValueError(f"ambiguous grid: rms={rms:.1f} mm, scale={scale:.3f}, yaw={yaw:.1f}")
    transform = cam.T.copy()
    transform[:2, :3] = rotation @ cam.R[:2]
    transform[:2, 3] = scale * rotation @ cam.C[:2] + shift
    transform[2, 3] = cam.C[2] * scale
    corrected = Camera(cam.K, cam.dist, transform, cam.W, cam.H)
    return Registration(corrected, float(rms), float(scale), float(yaw))
