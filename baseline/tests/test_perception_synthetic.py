"""Unit test of the front-camera cube localisation on synthetic ray-cast images.

Renders a distorted 480x640 image with the exact handout camera model (K, dist), a tan table with black tape,
and red / green cubes (shaded faces), then checks the recovered (x, y, yaw).
Run:  python tests/test_perception_synthetic.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from perception import CUBE_SIZE, DIST_FRONT, K_FRONT, Camera, detect_cubes, wrap_quarter  # noqa: E402

W, H = 640, 480


def nominal_T(cam_pos=(0.26, 0.316, 0.407), rot_err=np.zeros(3)):
    # OpenCV camera axes in world: x_cam = +y_w, y_cam = +x_w (robots at image top), z_cam = -z_w
    R = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1.0]])
    if np.any(rot_err):
        import cv2
        Re, _ = cv2.Rodrigues(np.asarray(rot_err, float))
        R = Re @ R
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = cam_pos
    return T


def ray_box(o, d, center, yaw, half):
    """Slab test of rays (N,3) against a yaw-rotated box. Returns t (inf if miss) and face normal id."""
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    ol = (o - center) @ R
    dl = d @ R
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = (-half - ol) / dl
        t2 = (half - ol) / dl
    tmin = np.minimum(t1, t2)
    tmax = np.maximum(t1, t2)
    tn = tmin.max(1)
    tf = tmax.min(1)
    hit = (tn <= tf) & (tf > 0)
    t = np.where(hit, tn, np.inf)
    face = tmin.argmax(1)  # 0/1 -> side, 2 -> top/bottom
    return t, face


def render(cubes, T_wc, noise=3.0, side_shade=0.65, seed=0, table_rgb=(205, 170, 120)):
    rng = np.random.default_rng(seed)
    cam = Camera(K_FRONT, DIST_FRONT, T_wc)
    us, vs = np.meshgrid(np.arange(W), np.arange(H))
    uv = np.stack([us.ravel(), vs.ravel()], -1).astype(np.float64)
    d = cam.rays_world(uv)
    o = np.repeat(cam.C[None], len(d), 0)
    img = np.zeros((len(d), 3))
    # table
    t_tab = np.where(d[:, 2] < 0, -o[:, 2] / d[:, 2], np.inf)
    P = o + t_tab[:, None] * d
    img[:] = table_rgb
    tape = np.zeros(len(d), bool)
    for y0 in (0.029, 0.213, 0.387, 0.571, 0.6):
        tape |= np.abs(P[:, 1] - y0) < 0.009
    for x0 in (0.159, 0.341):
        tape |= (np.abs(P[:, 0] - x0) < 0.009) & (P[:, 1] > 0.02) & (P[:, 1] < 0.58)
    img[tape] = (20, 20, 20)
    tbest = t_tab.copy()
    for (cx, cy, yaw, rgb, size) in cubes:
        half = np.array([size / 2] * 3)
        t, face = ray_box(o, d, np.array([cx, cy, size / 2]), yaw, half)
        m = t < tbest
        tbest[m] = t[m]
        shade = np.where(face[m] == 2, 1.0, side_shade)
        img[m] = np.array(rgb)[None] * shade[:, None]
    img += rng.normal(0, noise, img.shape)
    return np.clip(img, 0, 255).reshape(H, W, 3).astype(np.uint8)


def run(n=60, rot_err_deg=0.0, trans_err=0.0, side_shade=0.65, verbose=False):
    rng = np.random.default_rng(1)
    errs, yerrs = [], []
    for i in range(n):
        T_true = nominal_T()
        cubes = []
        # red in right box (2cm margin), green elsewhere in right box or middle box
        rx, ry = rng.uniform(0.188, 0.312), rng.uniform(0.416, 0.542)
        gx, gy = rng.uniform(0.188, 0.312), rng.uniform(0.242, 0.358)
        ryaw, gyaw = rng.uniform(-np.pi / 4, np.pi / 4, 2)
        size = rng.uniform(0.028, 0.032)
        cubes.append((rx, ry, ryaw, (220, 20, 20), size))
        cubes.append((gx, gy, gyaw, (10, 150, 50), size))
        if rot_err_deg or trans_err:
            T_true = nominal_T(cam_pos=np.array([0.26, 0.316, 0.407]) + rng.uniform(-trans_err, trans_err, 3),
                               rot_err=np.radians(rng.uniform(-rot_err_deg, rot_err_deg, 3)))
        img = render(cubes, T_true, side_shade=side_shade, seed=i)
        det = detect_cubes(img, Camera(K_FRONT, DIST_FRONT, nominal_T()))
        for name, (cx, cy, yaw, _, _) in zip(("red", "green"), cubes):
            e = det[name]
            if e is None:
                errs.append(np.inf)
                print("MISS", name, i)
                continue
            err = np.linalg.norm(e.xy - [cx, cy])
            yerr = abs(wrap_quarter(e.yaw - yaw))
            errs.append(err)
            yerrs.append(yerr)
            if verbose:
                print(f"{i:3d} {name:5s} true ({cx:.3f},{cy:.3f},{np.degrees(yaw):6.1f}) est ({e.xy[0]:.3f},"
                      f"{e.xy[1]:.3f},{np.degrees(e.yaw):6.1f}) err {1000 * err:5.1f} mm yaw {np.degrees(yerr):4.1f}")
    errs, yerrs = np.array(errs), np.degrees(np.array(yerrs))
    print(f"rot_err {rot_err_deg} deg trans_err {trans_err} m side_shade {side_shade}: pos err mm median "
          f"{1000 * np.median(errs):.2f} p90 {1000 * np.percentile(errs, 90):.2f} max {1000 * errs.max():.2f};"
          f" yaw err deg median {np.median(yerrs):.2f} max {yerrs.max():.2f}")
    return errs, yerrs


if __name__ == "__main__":
    import cv2
    T = nominal_T()
    img = render([(0.25, 0.48, 0.3, (220, 20, 20), 0.03), (0.22, 0.30, -0.2, (10, 150, 50), 0.03)], T)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "synthetic_front.png")
    cv2.imwrite(out, img[..., ::-1])
    e, y = run(60, verbose=False)
    assert np.median(e) < 0.002 and np.max(e) < 0.006, "nominal localisation error too large"
    assert np.max(y) < 4.0, "yaw error too large"
    run(60, side_shade=1.0)
    run(60, side_shade=0.35)
    run(60, rot_err_deg=2.0, trans_err=0.015)
    print("OK")
