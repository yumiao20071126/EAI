"""SO-101 forward / inverse kinematics in pure numpy, parsed from the course URDF.

Only the nominal kinematic model (URDF) and the nominal robot base placement are used. The controller feeds
it the *reported* joint state (which, under PerturbConfig.real(), contains a calibration bias the controller
does not know about).
"""
from __future__ import annotations

import os
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

URDF_PATH = os.environ.get(
    "SO101_URDF",
    str(Path(__file__).resolve().parents[1] / "track1_reference_scripts/assets/SO101/so101.urdf"),
)
ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]


def rpy_to_R(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def make_T(R=None, t=None):
    T = np.eye(4)
    if R is not None:
        T[:3, :3] = R
    if t is not None:
        T[:3, 3] = t
    return T


def rot_axis(axis, a):
    axis = np.asarray(axis, float)
    axis = axis / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def Rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


class SO101Kinematics:
    def __init__(self, urdf_path: str = URDF_PATH):
        root = ET.parse(urdf_path).getroot()
        self.joints = {}
        for j in root.findall("joint"):
            o = j.find("origin")
            xyz = np.array([float(v) for v in o.get("xyz").split()]) if o is not None else np.zeros(3)
            rpy = np.array([float(v) for v in o.get("rpy").split()]) if o is not None else np.zeros(3)
            ax = j.find("axis")
            axis = np.array([float(v) for v in ax.get("xyz").split()]) if ax is not None else np.zeros(3)
            lim = j.find("limit")
            lo, hi = (float(lim.get("lower")), float(lim.get("upper"))) if lim is not None else (-np.inf, np.inf)
            self.joints[j.get("name")] = dict(
                type=j.get("type"), parent=j.find("parent").get("link"), child=j.find("child").get("link"),
                T=make_T(rpy_to_R(*rpy), xyz), axis=axis, lower=lo, upper=hi)
        self.lower = np.array([self.joints[n]["lower"] for n in ARM_JOINTS])
        self.upper = np.array([self.joints[n]["upper"] for n in ARM_JOINTS])
        self.T_gripper_tcp = self.joints["gripper_frame_joint"]["T"]
        self.T_gripper_cam = self.joints["gripper_camera_joint"]["T"]
        self.gripper_joint = self.joints["gripper"]

    # ------------------------------------------------------------------ FK
    def fk_all(self, q, T_base=np.eye(4)):
        """q: 5 arm joints. Returns dict link_name -> 4x4 world transform."""
        out = {"base_link": T_base.copy()}
        T = T_base.copy()
        for name, a in zip(ARM_JOINTS, q):
            j = self.joints[name]
            T = T @ j["T"] @ make_T(rot_axis(j["axis"], a))
            out[j["child"]] = T.copy()
        out["gripper_frame_link"] = T @ self.T_gripper_tcp
        out["camera_link"] = T @ self.T_gripper_cam
        return out

    def fk_tcp(self, q, T_base=np.eye(4)):
        T = T_base.copy()
        for name, a in zip(ARM_JOINTS, q):
            j = self.joints[name]
            T = T @ j["T"] @ make_T(rot_axis(j["axis"], a))
        return T @ self.T_gripper_tcp, T

    def jaw_T(self, q_gripper):
        j = self.gripper_joint
        return j["T"] @ make_T(rot_axis(j["axis"], q_gripper))


# ---------------------------------------------------------------------------------------------- IK
# Grasp point in the gripper_link frame: midway between the fixed-jaw inner face (x=-0.0079) and the cube-size
# contact point, 9.2 cm along the approach axis (fingertips ~3 mm above the table when the cube centre is there).
GRASP_POINT_GL = np.array([0.0071, -0.0002, -0.092])


def _axis_residual(R, a_des, c_des, w_ori, w_yaw):
    """Orientation residuals: gripper_link z-axis -> -approach (a_des is the approach direction, pointing from
    wrist to fingertips), gripper_link x-axis (jaw closing direction) -> c_des (perpendicular to a_des)."""
    z = R[:, 2]
    x = R[:, 0]
    r1 = w_ori * (z + a_des)  # 3 residuals (z should be -approach)
    r2 = w_yaw * np.dot(x, np.cross(a_des, c_des))  # x orthogonal to the in-plane perpendicular of c
    r3 = w_yaw * 0.1 * (1.0 - np.dot(x, c_des))  # disambiguate sign (prefer x == +c)
    return np.concatenate([r1, [r2, r3]])


class IKSolver:
    """Damped-least-squares IK with an analytic geometric Jacobian (all SO-101 joint axes are local z)."""

    def __init__(self, kin: SO101Kinematics, T_base: np.ndarray, grasp_point=GRASP_POINT_GL):
        self.kin = kin
        self.T_base = np.asarray(T_base, float)
        self.g = np.asarray(grasp_point, float)
        self.lo = kin.lower + 1e-3
        self.hi = kin.upper - 1e-3
        self.A = [kin.joints[n]["T"] for n in ARM_JOINTS]

    def _fk(self, q):
        """Returns gripper_link transform and per-joint (axis, origin) in world."""
        T = self.T_base
        axes, origins = [], []
        for A, a in zip(self.A, q):
            T = T @ A
            axes.append(T[:3, 2].copy())
            origins.append(T[:3, 3].copy())
            c, s = np.cos(a), np.sin(a)
            T = T.copy()
            x, y = T[:3, 0].copy(), T[:3, 1].copy()
            T[:3, 0] = c * x + s * y
            T[:3, 1] = -s * x + c * y
        return T, axes, origins

    def point(self, q, local=None):
        """World position of a point given in gripper_link coordinates (default: grasp point)."""
        Tg, _, _ = self._fk(q)
        p = self.g if local is None else local
        return Tg[:3, :3] @ p + Tg[:3, 3], Tg

    def _res_jac(self, q, p_des, a_des, c_des, n_des, w_pos, w_ori, w_yaw, local, R_local=None):
        Tg, axes, origins = self._fk(q)
        loc = self.g if local is None else local
        p = Tg[:3, :3] @ loc + Tg[:3, 3]
        Rf = Tg[:3, :3] if R_local is None else Tg[:3, :3] @ R_local
        z = Rf[:, 2]
        x = Rf[:, 0]
        r = np.empty(8)
        r[0:3] = w_pos * (p - p_des)
        r[3:6] = w_ori * (z + a_des)
        r[6] = w_yaw * np.dot(x, n_des)
        r[7] = w_yaw * 0.1 * (1.0 - np.dot(x, c_des))
        J = np.empty((8, 5))
        # Batch the five axes. Repeated small np.cross calls dominate the
        # look-at and grasp searches inside a single console callback.
        w = np.asarray(axes)
        J[0:3] = w_pos * np.cross(w, p - origins).T
        J[3:6] = w_ori * np.cross(w, z).T
        dx = np.cross(w, x)
        J[6] = w_yaw * (dx @ n_des)
        J[7] = -w_yaw * 0.1 * (dx @ c_des)
        return r, J, p, z

    def solve(self, p_des, a_des, c_des, q_seeds, w_pos=100.0, w_ori=1.0, w_yaw=1.0, max_iter=80, tol=1e-10,
              local=None, R_local=None):
        """Returns (q, pos_err [m], approach-axis error [deg]) of the best seed."""
        p_des = np.asarray(p_des, float)
        a_des = np.asarray(a_des, float) / np.linalg.norm(a_des)
        c_des = np.asarray(c_des, float)
        c_des = c_des - np.dot(c_des, a_des) * a_des
        c_des /= np.linalg.norm(c_des)
        n_des = np.cross(a_des, c_des)
        best = None
        for q0 in q_seeds:
            q = np.clip(np.asarray(q0, float)[:5].copy(), self.lo, self.hi)
            lam = 1e-4
            r, J, p, z = self._res_jac(q, p_des, a_des, c_des, n_des, w_pos, w_ori, w_yaw, local, R_local)
            cost = r @ r
            for _ in range(max_iter):
                g = J.T @ r
                step = -np.linalg.solve(J.T @ J + lam * np.eye(5), g)
                qn = np.clip(q + step, self.lo, self.hi)
                rn, Jn, pn, zn = self._res_jac(qn, p_des, a_des, c_des, n_des, w_pos, w_ori, w_yaw, local, R_local)
                cn = rn @ rn
                if cn < cost:
                    dc = cost - cn
                    q, r, J, p, z, cost = qn, rn, Jn, pn, zn, cn
                    lam = max(lam * 0.3, 1e-8)
                    if cost < tol or dc < 1e-14:
                        break
                else:
                    lam *= 10
                    if lam > 1e4:
                        break
            pos_err = np.linalg.norm(p - p_des)
            ori_err = np.degrees(np.arccos(np.clip(-z @ a_des, -1, 1)))
            if best is None or cost < best[3]:
                best = (q, pos_err, ori_err, cost)
            if pos_err < 2e-4 and ori_err < 0.2:
                break
        return best[0], best[1], best[2]
