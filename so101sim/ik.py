"""Damped-least-squares IK for one SO-101 arm (5 arm joints) on a gripper site.

Target = site position (3) + gripper approach direction (pointing axis = gripper_link -z) + optional closing-axis
yaw. A 5-DOF arm can realize position + vertical approach + yaw exactly (top-down grasp: yaw via wrist_roll).
For far targets a tilted approach (pitch from vertical, inside the arm's vertical plane) extends the reach.

Usage (sim world frame, see layout.py):
    ik = ArmIK(model, "right")                      # model = env.unwrapped.model
    q5, err = ik.solve(q_init6, pos, yaw=0.3)       # top-down grasp at pos with closing axis yaw 0.3 rad
    q5, err = ik.solve(q_init6, pos, yaw=None, tilt=0.6)   # tilted approach, roll chosen automatically
Returns the 5 arm joint angles (pan, lift, elbow, wrist_flex, wrist_roll) and the residual position error (m).
"""
from __future__ import annotations

import mujoco
import numpy as np

ARM5 = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]


def wrap_pi(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class ArmIK:
    def __init__(self, model: mujoco.MjModel, side: str, site: str = "grasp"):
        self.m = model
        self.d = mujoco.MjData(model)
        self.side = side
        self.site_id = model.site(f"{side}/{site}").id
        self.body_id = model.body(f"{side}/gripper_link").id
        self.qadr = np.array([model.jnt_qposadr[model.joint(f"{side}/{j}").id] for j in ARM5])
        self.dadr = np.array([model.jnt_dofadr[model.joint(f"{side}/{j}").id] for j in ARM5])
        self.lo = np.array([model.jnt_range[model.joint(f"{side}/{j}").id][0] for j in ARM5])
        self.hi = np.array([model.jnt_range[model.joint(f"{side}/{j}").id][1] for j in ARM5])
        base = model.body(f"{side}/shoulder_link").id
        mujoco.mj_kinematics(model, self.d)
        self.pan_origin = self.d.xpos[base].copy()
        self._jp = np.zeros((3, model.nv))
        self._jr = np.zeros((3, model.nv))

    # ---------------------------------------------------------------- forward kinematics
    def fk(self, q5):
        self.d.qpos[self.qadr] = q5
        mujoco.mj_kinematics(self.m, self.d)
        pos = self.d.site_xpos[self.site_id].copy()
        R = self.d.xmat[self.body_id].reshape(3, 3).copy()
        return pos, R

    # ---------------------------------------------------------------- targets
    def approach_dir(self, pos, tilt: float):
        """Unit pointing direction of the gripper: straight down tilted by `tilt` rad radially outward."""
        d = pos[:2] - self.pan_origin[:2]
        az = np.arctan2(d[1], d[0])
        return np.array([np.sin(tilt) * np.cos(az), np.sin(tilt) * np.sin(az), -np.cos(tilt)])

    def solve(self, q_init, pos, yaw=None, tilt: float = 0.0, iters: int = 60, tol: float = 5e-4,
              w_rot: float = 0.15, damping: float = 2e-3, directed: bool = False):
        """Solve IK. q_init: 5 or 6 joint values (warm start). yaw: closing-axis yaw (rad, world) or None.

        The closing axis is gripper_link +x (fixed jaw -> moving jaw). With directed=False the axis is treated as
        symmetric mod pi; with directed=True the moving jaw is placed on the +yaw side. Returns (q5, pos_err).
        """
        pos = np.asarray(pos, dtype=float)
        q = np.clip(np.array(q_init[:5], dtype=float), self.lo, self.hi)
        a_des = self.approach_dir(pos, tilt)
        if yaw is not None:
            c_des = np.array([np.cos(yaw), np.sin(yaw), 0.0])
            c_des = c_des - a_des * (c_des @ a_des)
            c_des /= np.linalg.norm(c_des) + 1e-12
        m, d = self.m, self.d
        err_p = np.inf
        for _ in range(iters):
            d.qpos[self.qadr] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            p = d.site_xpos[self.site_id]
            R = d.xmat[self.body_id].reshape(3, 3)
            e_p = pos - p
            a = -R[:, 2]
            e_r = np.cross(a, a_des)  # rotate a toward a_des
            if yaw is not None:
                c = R[:, 0]
                # closing axis symmetric under 180 deg (two-finger grasp of a symmetric object)
                if (not directed) and c @ c_des < 0:
                    c_t = -c_des
                else:
                    c_t = c_des
                e_r = e_r + np.cross(c, c_t)
            err_p = np.linalg.norm(e_p)
            if err_p < tol and np.linalg.norm(e_r) < 2e-3:
                break
            mujoco.mj_jacSite(m, d, self._jp, self._jr, self.site_id)
            Jp = self._jp[:, self.dadr]
            Jr = self._jr[:, self.dadr]
            if yaw is None:
                # roll does not matter -> keep wrist_roll fixed (remove its column from the rotation task)
                Jr = Jr.copy()
            J = np.vstack([Jp, w_rot * Jr])
            e = np.concatenate([e_p, w_rot * e_r])
            JJ = J @ J.T + damping * np.eye(6)
            dq = J.T @ np.linalg.solve(JJ, e)
            if yaw is None:
                dq[4] = 0.0
            step = np.max(np.abs(dq))
            if step > 0.3:
                dq *= 0.3 / step
            q = np.clip(q + dq, self.lo, self.hi)
        d.qpos[self.qadr] = q
        mujoco.mj_kinematics(m, d)
        err_p = float(np.linalg.norm(pos - d.site_xpos[self.site_id]))
        return q, err_p

    def grasp_yaw_options(self, cube_yaw: float):
        """Closing-axis yaws that align with the cube's faces (4-fold symmetry -> 2 distinct mod pi)."""
        return [wrap_pi(cube_yaw), wrap_pi(cube_yaw + np.pi / 2)]


# ---------------------------------------------------------------------------------------------------------------
# Minimal approach tilt as a function of (horizontal distance r from the shoulder-pan axis, grasp-site height z).
# Top-down (tilt 0) is preferred; the SO-101 wrist_flex limit (+-1.658 rad) makes top-down infeasible for high or
# far targets, where the gripper must point forward-down instead.
_TILT_R = np.arange(0.04, 0.461, 0.02)
_TILT_Z = np.arange(-0.02, 0.341, 0.02)
_TILT_CANDS = np.round(np.arange(0.0, 1.41, 0.05), 3)
_WRIST_MARGIN = 0.07
_TILT_TABLE = None


def _compute_tilt_table(model):
    ik = ArmIK(model, "right")
    po = ik.pan_origin
    table = np.full((len(_TILT_R), len(_TILT_Z)), _TILT_CANDS[-1])
    for i, r in enumerate(_TILT_R):
        for j, z in enumerate(_TILT_Z):
            pos = np.array([po[0] + r, po[1], z])
            for t in _TILT_CANDS:
                seed = np.array([0.0, 0.0, 0.4, 1.0, 0.0])
                q, err = ik.solve(seed, pos, yaw=None, tilt=t, iters=150)
                if err < 1e-3 and q[3] < ik.hi[3] - _WRIST_MARGIN and q[3] > ik.lo[3] + _WRIST_MARGIN \
                        and q[1] > ik.lo[1] + 0.02 and q[2] > ik.lo[2] + 0.02 and q[2] < ik.hi[2] - 0.02:
                    table[i, j] = t
                    break
    # make it monotone non-decreasing in r for z fixed beyond the first feasible point (smoother motions)
    return table


def tilt_table(model=None):
    global _TILT_TABLE
    if _TILT_TABLE is not None:
        return _TILT_TABLE
    import os
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "tilt_table.npz")
    if os.path.exists(path):
        dat = np.load(path)
        if dat["table"].shape == (len(_TILT_R), len(_TILT_Z)):
            _TILT_TABLE = dat["table"]
            return _TILT_TABLE
    assert model is not None, "need a model to compute the tilt table"
    _TILT_TABLE = _compute_tilt_table(model)
    np.savez(path, table=_TILT_TABLE, r=_TILT_R, z=_TILT_Z)
    return _TILT_TABLE


def min_tilt(r: float, z: float, model=None) -> float:
    """Bilinear interpolation of the minimal feasible approach tilt (rad) at (r, z)."""
    T = tilt_table(model)
    fr = np.clip((r - _TILT_R[0]) / (_TILT_R[1] - _TILT_R[0]), 0, len(_TILT_R) - 1.001)
    fz = np.clip((z - _TILT_Z[0]) / (_TILT_Z[1] - _TILT_Z[0]), 0, len(_TILT_Z) - 1.001)
    i, j = int(fr), int(fz)
    a, b = fr - i, fz - j
    return float((1 - a) * (1 - b) * T[i, j] + a * (1 - b) * T[i + 1, j] + (1 - a) * b * T[i, j + 1] + a * b * T[i + 1, j + 1])
