"""Offline kinematic study: how well does eye-in-hand re-localisation cancel joint-calibration errors?
Perfect perception of the cube is assumed; the only error source is the (unknown) per-joint offset delta:
the controller believes FK(q_meas) while the true pose is FK(q_meas - delta).  For several look strategies
we report the residual distance between the actual grasp point and the cube centre."""
import math
import sys

import numpy as np

sys.path.insert(0, "/home/qhhu/yushi/proj/baseline")
sys.path.insert(0, "/home/qhhu/yushi/proj")
from calib import calibration_from_layout  # noqa: E402
from policy import CUBE_SIZE, DOWN, VisualIKPolicy  # noqa: E402

UP = -DOWN
pol = VisualIKPolicy("sort", calibration_from_layout())
rng = np.random.default_rng(0)
s = CUBE_SIZE
T_gc = pol.kin.T_gripper_cam @ pol.cal.wrist_T_link_cam  # gripper_link -> camera(cv)


def cam_pose(arm, q):
    _, Tg = pol.ik[arm].point(q)
    return Tg @ T_gc


def perceive(arm, q_cmd, delta, cube_xy):
    """Controller's estimate of the cube top-centre xy seen from the look pose q_cmd."""
    T_true = cam_pose(arm, q_cmd - delta)
    T_bel = cam_pose(arm, q_cmd)
    top = np.r_[cube_xy, s]
    d_cam = T_true[:3, :3].T @ (top - T_true[:3, 3])
    d_w = T_bel[:3, :3] @ d_cam
    lam = (s - T_bel[2, 3]) / d_w[2]
    return (T_bel[:3, 3] + lam * d_w)[:2]


def look_vertical_cam(arm, target, d, sol):
    """Camera optical axis vertical (down) through the target at distance d."""
    loc = pol._look_local(d)
    R_loc = T_gc[:3, :3]
    _, Tg = pol.ik[arm].point(sol["q"])
    c_cam = (Tg[:3, :3] @ R_loc)[:, 0]
    c_cam = np.r_[c_cam[:2], 0]
    c_cam /= np.linalg.norm(c_cam)
    q, pe, oe = pol.ik[arm].solve(target, UP, c_cam, [sol["q"]] + pol._seeds(arm, target)[1:3], w_ori=1.0,
                                  w_yaw=0.5, local=loc, R_local=R_loc)
    if pe > 0.002 or oe > 3:
        return None
    return q


def trial(arm, cube_xy, yaw, delta, strategy):
    loc_open = pol._local()
    zc = s / 2
    sol = pol._ik_grasp(arm, np.r_[cube_xy, zc], cube_xy, yaw, loc_open)
    if sol is None:
        return None
    xy = cube_xy.copy()
    if strategy == "front_only":
        pass
    else:
        if strategy == "softlook":
            plan = [((0.15, 0.13, 0.11), "soft"), ((0.10, 0.09, 0.08), "soft")]
        elif strategy == "vertcam":
            plan = [((0.15, 0.13, 0.11, 0.09), "vert"), ((0.10, 0.09, 0.08, 0.07), "vert")]
        elif strategy == "vertcam_close":
            plan = [((0.15, 0.13, 0.11, 0.09), "vert"), ((0.07, 0.06, 0.05), "vert")]
        elif strategy == "mixed":
            plan = [((0.15, 0.13, 0.11), "soft"), ((0.09, 0.08, 0.07, 0.06), "vert")]
        elif strategy.startswith("prelook"):
            h = float(strategy.split("_")[1]) if "_" in strategy else 0.05
            plan = [((0.15, 0.13, 0.11), "soft"), (h, "pre"), (h, "pre"), (h, "pre")]
        for dlist, kind in plan:
            q_look = None
            if kind == "pre":
                q_look, _ = pol._back_off(arm, np.r_[xy, zc], sol["a"], sol["c"], loc_open, dlist, sol["q"])
                dlist = ()
            for d in dlist:
                if kind == "soft":
                    q_look = pol._ik_look(arm, np.r_[xy, zc], d, sol["c"], sol["q"])
                else:
                    q_look = look_vertical_cam(arm, np.r_[xy, zc], d, sol)
                if q_look is not None:
                    break
            if q_look is None and kind == "vert":
                for d in dlist:
                    q_look = pol._ik_look(arm, np.r_[xy, zc], d, sol["c"], sol["q"])
                    if q_look is not None:
                        break
            if q_look is None:
                continue
            xy = perceive(arm, q_look, delta, cube_xy)
            sol2 = pol._ik_grasp(arm, np.r_[xy, zc], xy, yaw, loc_open, None, sol["q"])
            if sol2 is not None:
                sol = sol2
    q_g = sol["q"]
    actual, _ = pol.ik[arm].point(q_g - delta, loc_open)
    return actual - np.r_[cube_xy, zc]


regions = {"right_box": ("right", (0.188, 0.312, -0.542, -0.416)),
           "middle_box_right_arm": ("right", (0.188, 0.312, -0.358, -0.242)),
           "middle_box_left_arm": ("left", (0.188, 0.312, -0.358, -0.242))}
N = int(sys.argv[1]) if len(sys.argv) > 1 else 40
for name, (arm, (x0, x1, y0, y1)) in regions.items():
    cases = [(np.array([rng.uniform(x0, x1), rng.uniform(y0, y1)]), rng.uniform(-math.pi / 4, math.pi / 4),
              np.r_[np.radians(rng.uniform(-2, 2, 5))]) for _ in range(N)]
    for strat in sys.argv[2].split(",") if len(sys.argv) > 2 else ("front_only", "softlook", "prelook_0.05"):
        errs = []
        for xy, yaw, delta in cases:
            e = trial(arm, xy, yaw, delta, strat)
            if e is not None:
                errs.append(e)
        e = np.array(errs)
        exy = 1000 * np.linalg.norm(e[:, :2], axis=1)
        print(f"{name:22s} {strat:14s} xy err mm median {np.median(exy):5.1f} p90 {np.percentile(exy, 90):5.1f} "
              f"max {exy.max():5.1f} | z err mm median {1000 * np.median(np.abs(e[:, 2])):4.1f} "
              f"max {1000 * np.abs(e[:, 2]).max():4.1f}  (n={len(e)})", flush=True)
