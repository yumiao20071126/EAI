"""Check camera_params(): projecting the true cube center with (K, dist, T_world_cam) must land on the red blob.

Run: MUJOCO_GL=egl python -m so101sim.tests.test_camera
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from so101sim import PerturbConfig, make_env, make_expert  # noqa: E402


def project(params, p_world):
    T = params["T_world_cam"]
    R_cw = T[:3, :3].T
    t_cw = -R_cw @ T[:3, 3]
    rvec, _ = cv2.Rodrigues(R_cw)
    px, _ = cv2.projectPoints(p_world.reshape(1, 3), rvec, t_cw, params["K"], params["dist"])
    return px.ravel()


def red_centroid(img):
    r, g, b = [img[..., i].astype(int) for i in range(3)]
    m = (r > 120) & (g < 80) & (b < 80)
    if m.sum() < 3:
        return None
    ys, xs = np.nonzero(m)
    return np.array([xs.mean(), ys.mean()])


def main():
    for size in [(96, 128), (240, 320), None]:
        for pert in (PerturbConfig.none(), PerturbConfig.real()):
            env = make_env("lift", image_size=size, perturb=pert)
            errs = {"front": [], "right_wrist": []}
            for seed in range(5):
                obs, info = env.reset(seed=seed)
                ex = make_expert("lift")
                ex.reset(env)
                for k in range(12):  # move a bit so the right wrist camera sees the cube
                    obs, *_ = env.step(ex.act(env))
                for cam in errs:
                    # cube top-face center is what the camera mostly sees
                    p = info_p = env.priv_state()["red_pos"] + np.array([0, 0, env.cube_half["red"]])
                    uv = project(env.camera_params(cam), p)
                    c = red_centroid(obs["images"][cam])
                    if c is not None:
                        errs[cam].append(np.linalg.norm(uv - c) / obs["images"][cam].shape[1])
            tag = "real" if not pert.is_none else "nominal"
            print(f"size {size} {tag:8s}: " + "  ".join(
                f"{k}: median |proj - red centroid| = {np.median(v) * 100:.2f}% of width (n={len(v)})" for k, v in errs.items()))
            env.close()


if __name__ == "__main__":
    main()
