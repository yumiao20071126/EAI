"""Gymnasium environment: dual SO-101 tabletop tasks (lift / stack / sort) in MuJoCo.

See README.md for the API. World frame: layout.py (NOTE y_sim = -y_SPEC).
"""
from __future__ import annotations

import collections
import dataclasses
import os
from typing import Optional, Sequence

import gymnasium as gym
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as Rot

from . import cameras as C
from . import layout as L
from .scene import ARM_JOINTS, build_mjcf

CONTROL_DT = 0.05  # 20 Hz
HOME = np.r_[L.PARK_RAD, 0.]   # per-arm home pose (rad)
GRIPPER_OPEN = 0.7      # rad, jaw opening used by the expert (~6 cm gap)
GRIPPER_CLOSED = -0.1   # rad, commanded when squeezing (actuator torque-limited)
MAX_STEPS = {"lift": 300, "stack": 400, "sort": 600}
PROMPTS = {
    "lift": "Lift the red cube.",
    "stack": "Stack the red cube on top of the green cube.",
    "sort": "Put the red cube into the right box and the green cube into the left box.",
}
CAMERAS = ("front", "left_wrist", "right_wrist")
_PARK = {"green": np.array([0.55, -1.10, L.CUBE_HALF]), "red": np.array([0.55, -1.0, L.CUBE_HALF])}


@dataclasses.dataclass(frozen=True)
class PerturbConfig:
    """Per-episode perturbations, all sampled deterministically from the reset seed."""
    cam_trans: float = 0.0            # front-camera extrinsic translation error, per axis U(-a, a) [m]
    cam_rot_deg: float = 0.0          # front-camera rotation error angle U(-a, a) about a random axis [deg]
    joint_offset_deg: float = 0.0     # per-joint calibration offset U(-a, a) [deg] (reported state AND servo)
    gain_frac: float = 0.0            # actuator gain (kp, kv) scale U(1-a, 1+a)
    cube_size: tuple = (0.03, 0.03)   # cube edge length U(lo, hi) [m], per cube
    friction: tuple = (1.0, 1.0)      # cube friction scale U(lo, hi), per cube
    light: float = 0.0                # lighting intensity jitter (+-frac) and direction jitter
    color: float = 0.0                # RGB jitter amplitude on cube / table / tape colors
    image_noise: float = 0.0          # Gaussian pixel noise std (0-255 units)
    # ---- stress-test terms (added for hard(); default off, drawn from a separate RNG stream) ----
    wrist_cam_trans: float = 0.0      # wrist-camera mount translation error, per axis U(-a, a) [m] (rendering only)
    wrist_cam_rot_deg: float = 0.0    # wrist-camera mount rotation error U(-a, a) about a random axis [deg]
    servo_deadband_deg: float = 0.0   # servo ignores targets with |target - q| < deadband (holds current position)
    obs_latency_steps: int = 0        # observations (images AND state) delayed by k control steps

    @staticmethod
    def none() -> "PerturbConfig":
        return PerturbConfig()

    @staticmethod
    def real() -> "PerturbConfig":
        return PerturbConfig(cam_trans=0.015, cam_rot_deg=2.0, joint_offset_deg=2.0, gain_frac=0.2,
                             cube_size=(0.028, 0.032), friction=(0.6, 1.2), light=0.3, color=0.06,
                             image_noise=4.0)

    @staticmethod
    def hard() -> "PerturbConfig":
        """Held-out stress test (evaluation only; never train/tune on it): ~2x real() + wrist-camera mount error,
        servo deadband and 1-step observation latency."""
        return PerturbConfig(cam_trans=0.03, cam_rot_deg=4.0, joint_offset_deg=4.0, gain_frac=0.3,
                             cube_size=(0.027, 0.033), friction=(0.5, 1.2), light=0.5, color=0.10,
                             image_noise=6.0, wrist_cam_trans=0.004, wrist_cam_rot_deg=3.0,
                             servo_deadband_deg=0.5, obs_latency_steps=1)

    @property
    def is_none(self) -> bool:
        return self == PerturbConfig()


def _quat_to_yaw(q):
    w, x, y, z = q
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


class SO101Env(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(self, task: str = "lift", image_size: Optional[Sequence[int]] = (96, 128),
                 cameras: Sequence[str] = CAMERAS, distort_front: bool = True,
                 perturb: Optional[PerturbConfig] = None, max_steps: Optional[int] = None,
                 render: bool = True, control_hz: int = 20, arm_contacts: Optional[bool] = None):
        assert task in MAX_STEPS, task
        if control_hz not in (20, 30):
            raise ValueError("Control rate must be 20 or 30 Hz")
        self.control_hz = control_hz
        self.metadata = dict(type(self).metadata, render_fps=control_hz)
        self.arm_contacts = task == "sort" if arm_contacts is None else arm_contacts
        self.arm_contact = False
        self.arm_contact_ever = False
        self.task = task
        self.image_size = tuple(image_size) if image_size is not None else (L.FRONT_H, L.FRONT_W)
        self.cameras = tuple(cameras)
        for c in self.cameras:
            assert c in CAMERAS, c
        self.distort_front = distort_front
        self.perturb = perturb if perturb is not None else PerturbConfig.none()
        self.max_steps = max_steps if max_steps is not None else round(MAX_STEPS[task] * control_hz / 20)
        self.do_render = render

        self.model = mujoco.MjModel.from_xml_string(build_mjcf(arm_contacts=self.arm_contacts))
        self.data = mujoco.MjData(self.model)
        m = self.model
        self._ticks = 1.0 / (control_hz * m.opt.timestep)
        self.n_substeps = round(self._ticks)
        self.qadr = {s: np.array([m.jnt_qposadr[m.joint(f"{s}/{j}").id] for j in ARM_JOINTS]) for s in ("left", "right")}
        self.dadr = {s: np.array([m.jnt_dofadr[m.joint(f"{s}/{j}").id] for j in ARM_JOINTS]) for s in ("left", "right")}
        self.act_ids = {s: np.array([m.actuator(f"{s}/{j}").id for j in ARM_JOINTS]) for s in ("left", "right")}
        self.jlo = np.concatenate([[m.jnt_range[m.joint(f"{s}/{j}").id][0] for j in ARM_JOINTS] for s in ("left", "right")])
        self.jhi = np.concatenate([[m.jnt_range[m.joint(f"{s}/{j}").id][1] for j in ARM_JOINTS] for s in ("left", "right")])
        self.cube_jadr = {c: m.jnt_qposadr[m.joint(f"{c}_cube").id] for c in ("red", "green")}
        self.cube_dadr = {c: m.jnt_dofadr[m.joint(f"{c}_cube").id] for c in ("red", "green")}
        self.cube_gid = {c: m.geom(f"{c}_cube").id for c in ("red", "green")}
        self.cube_bid = {c: m.body(f"{c}_cube").id for c in ("red", "green")}
        self.pad_gid = {s: (m.geom(f"{s}/fixed_pad").id, m.geom(f"{s}/moving_pad").id) for s in ("left", "right")}
        self.robot_gids = {s: set(i for i in range(m.ngeom) if m.body(m.geom_bodyid[i]).name.startswith(s + "/")
                                  and m.geom_contype[i] != 0) for s in ("left", "right")}
        self._arm_ids = np.zeros(m.ngeom, dtype=np.int8)
        self._arm_ids[list(self.robot_gids["left"])] = -1
        self._arm_ids[list(self.robot_gids["right"])] = 1
        self.grasp_sid = {s: m.site(f"{s}/grasp").id for s in ("left", "right")}
        self.tcp_sid = {s: m.site(f"{s}/tcp").id for s in ("left", "right")}
        self.grip_bid = {s: m.body(f"{s}/gripper_link").id for s in ("left", "right")}
        self.front_cid = m.camera("front").id
        self.wrist_cid = {s: m.camera(f"{s}/wrist_cam").id for s in ("left", "right")}
        self.table_gid = m.geom("table").id

        # nominal values (restored every reset before applying perturbations)
        self._nom = dict(
            gainprm=m.actuator_gainprm.copy(), biasprm=m.actuator_biasprm.copy(),
            geom_size=m.geom_size.copy(), geom_rbound=m.geom_rbound.copy(), geom_aabb=m.geom_aabb.copy(),
            geom_friction=m.geom_friction.copy(), body_inertia=m.body_inertia.copy(),
            mat_rgba=m.mat_rgba.copy(), light_diffuse=m.light_diffuse.copy(), light_dir=m.light_dir.copy(),
            cam_pos=m.cam_pos.copy(), cam_quat=m.cam_quat.copy(),
            head_amb=m.vis.headlight.ambient.copy(), head_dif=m.vis.headlight.diffuse.copy(),
        )
        self._mat_ids = [m.material(n).id for n in ("red", "green", "table", "tape")]

        # rendering setup
        H, W = self.image_size
        self._renderers = {}
        self._check_gpu_renderer = os.environ.get("TRACK1_REQUIRE_GPU_RENDER") == "1"
        if self.do_render:
            sizes = {}
            if "front" in self.cameras:
                if distort_front:
                    self.front_rig = C.front_rig(H, W)
                    fh, fw = self.front_rig.render_h, self.front_rig.render_w
                    self._front_fovy = self.front_rig.fovy_deg
                else:
                    self.front_rig = None
                    f = 0.6 * L.FRONT_K[0, 0] * W / L.FRONT_W
                    fh, fw = H, W
                    self._front_fovy = float(np.degrees(2 * np.arctan((H / 2) / f)))
                self._front_size = (fh, fw)
                sizes["front"] = (fh, fw)
            if any(c.endswith("wrist") for c in self.cameras):
                sizes["wrist"] = (H, W)
            # Allocate each GL offscreen buffer only as large as needed (saves GPU memory; the viewport is always
            # (0, 0, w, h), so rendered pixels are identical). The model keeps its 1280x1024 setting for user renderers.
            vis = m.vis.global_
            off0 = (vis.offwidth, vis.offheight)
            try:
                vis.offwidth = max(w for _, w in sizes.values()) if sizes else off0[0]
                vis.offheight = max(h for h, _ in sizes.values()) if sizes else off0[1]
                for k, (h, w) in sizes.items():
                    self._renderers[k] = mujoco.Renderer(m, h, w)
            finally:
                vis.offwidth, vis.offheight = off0

        self.action_space = gym.spaces.Box(low=self.jlo.astype(np.float32), high=self.jhi.astype(np.float32),
                                           dtype=np.float32)
        self.observation_space = gym.spaces.Dict({
            "images": gym.spaces.Dict({c: gym.spaces.Box(0, 255, (H, W, 3), dtype=np.uint8) for c in self.cameras}),
            "state": gym.spaces.Dict({
                "left_arm": gym.spaces.Box(-np.inf, np.inf, (6,), dtype=np.float32),
                "right_arm": gym.spaces.Box(-np.inf, np.inf, (6,), dtype=np.float32),
            }),
            "prompt": gym.spaces.Text(max_length=256, charset=frozenset("".join(PROMPTS.values()))),
        })
        self.joint_offset = np.zeros(12)
        self.cube_half = {"red": L.CUBE_HALF, "green": L.CUBE_HALF}
        self.active_cubes = ("red",)
        self._seed = None
        self._step = 0
        self._stable = 0
        self._rng_noise = np.random.default_rng(0)
        self._last_action = np.concatenate([HOME, HOME])
        self.cam_T_true = None
        self._obs_buf = None    # observation-latency buffer (only used if perturb.obs_latency_steps > 0)

    # ------------------------------------------------------------------ helpers
    def q_true(self) -> np.ndarray:
        return np.concatenate([self.data.qpos[self.qadr["left"]], self.data.qpos[self.qadr["right"]]]).copy()

    def q_measured(self) -> np.ndarray:
        return self.q_true() + self.joint_offset

    def cube_pose(self, c):
        a = self.cube_jadr[c]
        return self.data.qpos[a:a + 3].copy(), self.data.qpos[a + 3:a + 7].copy()

    def _set_cube(self, c, pos, yaw):
        a = self.cube_jadr[c]
        self.data.qpos[a:a + 3] = pos
        self.data.qpos[a + 3:a + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        da = self.cube_dadr[c]
        self.data.qvel[da:da + 6] = 0

    def cube_bottom_z(self, c):
        pos, quat = self.cube_pose(c)
        R = Rot.from_quat([quat[1], quat[2], quat[3], quat[0]]).as_matrix()
        h = self.cube_half[c]
        # lowest corner
        return float(pos[2] - h * np.abs(R[2]).sum())

    def contacts(self):
        """Set of (geom1, geom2) pairs in contact (sorted)."""
        d = self.data
        out = set()
        for i in range(d.ncon):
            g1, g2 = d.contact[i].geom1, d.contact[i].geom2
            out.add((min(g1, g2), max(g1, g2)))
        return out

    def grasp_flags(self, con=None):
        con = self.contacts() if con is None else con
        flags = {}
        for s in ("left", "right"):
            fp, mp = self.pad_gid[s]
            for c in ("red", "green"):
                g = self.cube_gid[c]
                tf = (min(fp, g), max(fp, g)) in con
                tm = (min(mp, g), max(mp, g)) in con
                touch_any = any((min(r, g), max(r, g)) in con for r in self.robot_gids[s])
                flags[f"{s}_grasp_{c}"] = bool(tf and tm)
                flags[f"{s}_touch_{c}"] = bool(touch_any)
        return flags

    def priv_state(self) -> dict:
        d = self.data
        out = {}
        for c in ("red", "green"):
            p, q = self.cube_pose(c)
            out[f"{c}_pos"] = p
            out[f"{c}_quat"] = q
            out[f"{c}_yaw"] = _quat_to_yaw(q)
            out[f"{c}_half"] = self.cube_half[c]
            da = self.cube_dadr[c]
            out[f"{c}_linvel"] = d.qvel[da:da + 3].copy()
        for s in ("left", "right"):
            out[f"{s}_ee_pos"] = d.site_xpos[self.grasp_sid[s]].copy()
            out[f"{s}_tcp_pos"] = d.site_xpos[self.tcp_sid[s]].copy()
            q = np.zeros(4)
            mujoco.mju_mat2Quat(q, d.xmat[self.grip_bid[s]])
            out[f"{s}_ee_quat"] = q
            out[f"{s}_ee_xmat"] = d.xmat[self.grip_bid[s]].reshape(3, 3).copy()
        con = self.contacts()
        for c in ("red", "green"):
            g = self.cube_gid[c]
            out[f"{c}_bottom_z"] = self.cube_bottom_z(c)
            out[f"{c}_table_contact"] = (min(g, self.table_gid), max(g, self.table_gid)) in con
        out.update(self.grasp_flags(con))
        gr, gg = self.cube_gid["red"], self.cube_gid["green"]
        out["cubes_touch"] = (min(gr, gg), max(gr, gg)) in con
        out["q_true"] = self.q_true()
        out["joint_offset"] = self.joint_offset.copy()
        out["active_cubes"] = self.active_cubes
        return out

    # ------------------------------------------------------------------ cameras
    def camera_params(self, name: str = "front") -> dict:
        H, W = self.image_size
        if name == "front":
            T = np.eye(4)
            T[:3, :3] = L.FRONT_R_WORLD_CV
            T[:3, 3] = L.FRONT_CAM_POS
            if self.distort_front:
                K = C.scaled_front_K(H, W)
                dist = L.FRONT_DIST.copy()
            else:
                f = 0.6 * L.FRONT_K[0, 0] * W / L.FRONT_W
                K = np.array([[f, 0, (W - 1) / 2], [0, f, (H - 1) / 2], [0, 0, 1.0]])
                dist = np.zeros(5)
            return dict(K=K, dist=dist, T_world_cam=T, width=W, height=H, nominal=True)
        side = name.replace("_wrist", "")
        cid = self.model.camera(f"{side}/wrist_cam").id
        f = (H / 2) / np.tan(np.radians(L.WRIST_FOVY_DEG) / 2)
        K = np.array([[f, 0, (W - 1) / 2], [0, f, (H - 1) / 2], [0, 0, 1.0]])
        Rmj = self.data.cam_xmat[cid].reshape(3, 3)
        T = np.eye(4)
        T[:3, :3] = np.stack([Rmj[:, 0], -Rmj[:, 1], -Rmj[:, 2]], 1)
        T[:3, 3] = self.data.cam_xpos[cid]
        return dict(K=K, dist=np.zeros(5), T_world_cam=T, width=W, height=H, nominal=False)

    def wrist_cam_pose_from_joints(self, side: str, q6) -> np.ndarray:
        """T_world_cam (4x4, OpenCV convention) of a wrist camera computed by forward kinematics from the given joint
        values (e.g. the MEASURED state, as a real controller would; under real() this differs from the true pose)."""
        if not hasattr(self, "_fk_data"):
            # separate nominal model: the wrist-camera MOUNT error of PerturbConfig.hard() is never visible here
            self._fk_model = mujoco.MjModel.from_xml_string(build_mjcf())
            self._fk_data = mujoco.MjData(self._fk_model)
        d = self._fk_data
        d.qpos[self.qadr[side]] = np.asarray(q6, dtype=np.float64)[:6]
        mujoco.mj_kinematics(self._fk_model, d)
        mujoco.mj_comPos(self._fk_model, d)
        mujoco.mj_camlight(self._fk_model, d)
        cid = self._fk_model.camera(f"{side}/wrist_cam").id
        Rmj = d.cam_xmat[cid].reshape(3, 3)
        T = np.eye(4)
        T[:3, :3] = np.stack([Rmj[:, 0], -Rmj[:, 1], -Rmj[:, 2]], 1)
        T[:3, 3] = d.cam_xpos[cid]
        return T

    def render_images(self) -> dict:
        imgs = {}
        if not self.do_render:
            H, W = self.image_size
            return {c: np.zeros((H, W, 3), np.uint8) for c in self.cameras}
        for c in self.cameras:
            if c == "front":
                r = self._renderers["front"]
                self.model.cam_fovy[self.front_cid] = self._front_fovy
                r.update_scene(self.data, camera="front")
                img = r.render()
                if self.front_rig is not None:
                    img = self.front_rig.distort(img)
                imgs[c] = img
            else:
                r = self._renderers["wrist"]
                side = c.replace("_wrist", "")
                r.update_scene(self.data, camera=f"{side}/wrist_cam")
                imgs[c] = r.render().copy()
        if self._check_gpu_renderer:
            from OpenGL import GL
            renderer = (GL.glGetString(GL.GL_RENDERER) or b"").decode()
            if os.environ.get("MUJOCO_GL") != "egl" or "NVIDIA" not in renderer:
                raise RuntimeError(f"Expected NVIDIA EGL rendering, got {renderer!r}")
            print("GL_RENDERER", renderer, flush=True)
            self._check_gpu_renderer = False
        if self.perturb.image_noise > 0:
            for c in imgs:
                n = self._rng_noise.standard_normal(imgs[c].shape, dtype=np.float32)
                n *= self.perturb.image_noise
                n += imgs[c]
                np.clip(n, 0, 255, out=n)
                imgs[c] = n.astype(np.uint8)
        return imgs

    # ------------------------------------------------------------------ perturbations
    def _restore_nominal(self):
        m, n = self.model, self._nom
        m.actuator_gainprm[:] = n["gainprm"]
        m.actuator_biasprm[:] = n["biasprm"]
        m.geom_size[:] = n["geom_size"]
        m.geom_rbound[:] = n["geom_rbound"]
        m.geom_aabb[:] = n["geom_aabb"]
        m.geom_friction[:] = n["geom_friction"]
        m.body_inertia[:] = n["body_inertia"]
        m.mat_rgba[:] = n["mat_rgba"]
        m.light_diffuse[:] = n["light_diffuse"]
        m.light_dir[:] = n["light_dir"]
        m.cam_pos[:] = n["cam_pos"]
        m.cam_quat[:] = n["cam_quat"]
        m.vis.headlight.ambient[:] = n["head_amb"]
        m.vis.headlight.diffuse[:] = n["head_dif"]
        self.joint_offset = np.zeros(12)
        self.cube_half = {"red": L.CUBE_HALF, "green": L.CUBE_HALF}

    def _apply_perturb(self, rng: np.random.Generator):
        p, m = self.perturb, self.model
        # always draw the same number of samples so that streams stay aligned across configs
        u_cam_t = rng.uniform(-1, 1, 3)
        u_cam_axis = rng.normal(size=3)
        u_cam_ang = rng.uniform(-1, 1)
        u_joint = rng.uniform(-1, 1, 12)
        u_gain = rng.uniform(-1, 1, 12)
        u_size = rng.uniform(0, 1, 2)
        u_fric = rng.uniform(0, 1, 2)
        u_light = rng.uniform(-1, 1, 4)
        u_color = rng.uniform(-1, 1, (4, 3))
        # front camera extrinsics (actual camera moves; camera_params() keeps reporting the nominal pose)
        if p.cam_trans > 0 or p.cam_rot_deg > 0:
            m.cam_pos[self.front_cid] = self._nom["cam_pos"][self.front_cid] + p.cam_trans * u_cam_t
            axis = u_cam_axis / (np.linalg.norm(u_cam_axis) + 1e-9)
            dR = Rot.from_rotvec(axis * np.radians(p.cam_rot_deg) * u_cam_ang)
            q0 = self._nom["cam_quat"][self.front_cid]
            R0 = Rot.from_quat([q0[1], q0[2], q0[3], q0[0]])
            qn = (dR * R0).as_quat()
            m.cam_quat[self.front_cid] = [qn[3], qn[0], qn[1], qn[2]]
        # joint calibration offsets
        self.joint_offset = np.radians(p.joint_offset_deg) * u_joint
        # actuator gains
        if p.gain_frac > 0:
            for k, s in enumerate(("left", "right")):
                for j, aid in enumerate(self.act_ids[s]):
                    sc = 1.0 + p.gain_frac * u_gain[6 * k + j]
                    m.actuator_gainprm[aid, 0] = self._nom["gainprm"][aid, 0] * sc
                    m.actuator_biasprm[aid, 1] = self._nom["biasprm"][aid, 1] * sc
                    m.actuator_biasprm[aid, 2] = self._nom["biasprm"][aid, 2] * sc
        # cube sizes / friction
        for k, c in enumerate(("red", "green")):
            edge = p.cube_size[0] + (p.cube_size[1] - p.cube_size[0]) * u_size[k]
            h = edge / 2
            self.cube_half[c] = h
            g = self.cube_gid[c]
            m.geom_size[g] = [h, h, h]
            m.geom_rbound[g] = h * np.sqrt(3)
            m.geom_aabb[g] = [0, 0, 0, h, h, h]
            b = self.cube_bid[c]
            m.body_inertia[b] = L.CUBE_MASS * (2 * h) ** 2 / 6
            fs = p.friction[0] + (p.friction[1] - p.friction[0]) * u_fric[k]
            m.geom_friction[g, 0] = self._nom["geom_friction"][g, 0] * fs
        # lighting
        if p.light > 0:
            sc = 1.0 + p.light * u_light[0]
            m.light_diffuse[:] = self._nom["light_diffuse"] * sc
            m.vis.headlight.ambient[:] = self._nom["head_amb"] * (1.0 + p.light * u_light[1])
            m.vis.headlight.diffuse[:] = self._nom["head_dif"] * (1.0 + p.light * u_light[1])
            d0 = self._nom["light_dir"][0].copy()
            d0[:2] += p.light * u_light[2:4]
            m.light_dir[0] = d0 / np.linalg.norm(d0)
        # colors
        if p.color > 0:
            for k, mid in enumerate(self._mat_ids):
                rgb = self._nom["mat_rgba"][mid, :3] + p.color * u_color[k]
                m.mat_rgba[mid, :3] = np.clip(rgb, 0, 1)

    def _apply_perturb_extra(self, rng: np.random.Generator):
        """Stress-test terms (wrist-camera mount error). Separate RNG stream -> existing draws are unaffected."""
        p, m = self.perturb, self.model
        u = {s: (rng.uniform(-1, 1, 3), rng.normal(size=3), rng.uniform(-1, 1)) for s in ("left", "right")}
        if p.wrist_cam_trans > 0 or p.wrist_cam_rot_deg > 0:
            for s in ("left", "right"):
                cid = self.wrist_cid[s]
                u_t, u_axis, u_ang = u[s]
                m.cam_pos[cid] = self._nom["cam_pos"][cid] + p.wrist_cam_trans * u_t
                axis = u_axis / (np.linalg.norm(u_axis) + 1e-9)
                dR = Rot.from_rotvec(axis * np.radians(p.wrist_cam_rot_deg) * u_ang)   # about the camera's own axes
                q0 = self._nom["cam_quat"][cid]
                qn = (Rot.from_quat([q0[1], q0[2], q0[3], q0[0]]) * dR).as_quat()
                m.cam_quat[cid] = [qn[3], qn[0], qn[1], qn[2]]

    # ------------------------------------------------------------------ initial state
    def _sample_init(self, rng: np.random.Generator):
        def sample_in(box, margin):
            x0, x1, y0, y1 = L.BOXES[box]
            return np.array([rng.uniform(x0 + margin, x1 - margin), rng.uniform(y0 + margin, y1 - margin)])

        yaw_r = rng.uniform(-np.pi / 4, np.pi / 4)
        yaw_g = rng.uniform(-np.pi / 4, np.pi / 4)
        q_noise = rng.uniform(-0.03, 0.03, 12)
        # Use a common worst-case footprint so the same seed still produces
        # matched layouts under nominal, real and hard conditions.
        half = max(0.017, *self.cube_half.values())
        box = "middle" if self.task == "sort" else "right"
        separation = max(0.05 if self.task == "stack" else 0.045, 2 * np.sqrt(2) * half)
        for _ in range(1000):
            pr = sample_in(box, 0.02)
            pg = None if self.task == "lift" else sample_in(box, 0.02)
            if pg is not None and np.linalg.norm(pr - pg) < separation:
                continue
            if all(L.in_box(p, box, half * (abs(np.cos(yaw)) + abs(np.sin(yaw))))
                   for p, yaw in ((pr, yaw_r), (pg, yaw_g)) if p is not None):
                return pr, pg, yaw_r, yaw_g, q_noise
        raise ValueError("No valid initial placement for the configured cube sizes")

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        if seed is None:
            seed = int(np.random.SeedSequence().generate_state(1)[0]) if self._seed is None else self._seed + 1
        self._seed = int(seed)
        ss = np.random.SeedSequence(self._seed)
        rng_init, rng_pert, rng_noise = [np.random.default_rng(s) for s in ss.spawn(3)]
        self._rng_noise = rng_noise
        self._restore_nominal()
        self._apply_perturb(rng_pert)
        # independent 4th stream for the stress-test terms (spawn_key (3,), disjoint from the 3 streams above)
        self._apply_perturb_extra(np.random.default_rng(np.random.SeedSequence(self._seed, spawn_key=(3,))))

        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        # Place the *measured* console reset pose before the first observation
        # and latency buffer, not by teleporting the arm after reset.
        initial = (options or {}).get("start_state", {})
        # Only the virtual console can request jaw saturation. Keep the sampled
        # calibration error and report the actual reading at the mechanical stop.
        allow_jaw_stop = (options or {}).get("allow_jaw_stop", False)
        self.reset_jaw_stop_deg = {}
        for attempt in range(100):
            pr, pg, yaw_r, yaw_g, q_noise = self._sample_init(rng_init)
            hr, hg = self.cube_half["red"], self.cube_half["green"]
            self._set_cube("red", [pr[0], pr[1], hr], yaw_r)
            if pg is None:
                self._set_cube("green", _PARK["green"], 0.0)
                self.active_cubes = ("red",)
            else:
                self._set_cube("green", [pg[0], pg[1], hg], yaw_g)
                self.active_cubes = ("red", "green")
            q0 = np.concatenate([HOME, HOME]) + q_noise
            q0[5] = q0[11] = 0.0
            for side, measured in initial.items():
                if side not in self.qadr or np.shape(measured) != (6,) or not np.isfinite(measured).all():
                    raise ValueError("Expected a finite six-joint start_state per arm")
                sl = slice(0, 6) if side == "left" else slice(6, 12)
                q0[sl] = np.asarray(measured) - self.joint_offset[sl]
                jaw = sl.stop - 1
                if allow_jaw_stop and self.jlo[jaw] <= measured[5] <= self.jhi[jaw]:
                    stopped = np.clip(q0[jaw], self.jlo[jaw], self.jhi[jaw])
                    if stopped != q0[jaw]:
                        self.reset_jaw_stop_deg[side] = float(np.rad2deg(stopped - q0[jaw]))
                        q0[jaw] = stopped
            if np.any(q0 < self.jlo) or np.any(q0 > self.jhi):
                raise ValueError("Specified start pose outside the URDF limits")
            for k, s in enumerate(("left", "right")):
                d.qpos[self.qadr[s]] = q0[6 * k:6 * k + 6]
            mujoco.mj_forward(m, d)
            if not initial:
                break
            if self._arms_touch():
                raise ValueError("Arms overlap at reset")
            flags = self.grasp_flags()
            if not any(flags[f"{s}_touch_{c}"] for s in self.qadr for c in self.active_cubes):
                break
        else:
            raise ValueError("Failed to place cubes clear of the start pose")
        self.reset_resamples = attempt
        # servo targets: hold the current (measured) pose
        self._last_action = (q0 + self.joint_offset).astype(np.float32)
        self._apply_action(self._last_action)
        mujoco.mj_forward(m, d)
        # settle cubes
        for _ in range(10):
            mujoco.mj_step(m, d)
        self._step = 0
        self._stable = 0
        self.arm_contact = self.arm_contact_ever = self._arms_touch()
        obs = self._obs()
        k = int(self.perturb.obs_latency_steps)
        if k > 0:
            self._obs_buf = collections.deque([obs] * (k + 1), maxlen=k + 1)
            obs = _copy_obs(self._obs_buf[0])
        else:
            self._obs_buf = None
        info = self._info(success=False)
        return obs, info

    # ------------------------------------------------------------------ step
    def _apply_action(self, action):
        a = np.asarray(action, dtype=np.float64).reshape(12)
        if not np.isfinite(a).all():
            raise ValueError("Non-finite joint target")
        target = np.clip(a - self.joint_offset, self.jlo, self.jhi)
        self.data.ctrl[self.act_ids["left"]] = target[:6]
        self.data.ctrl[self.act_ids["right"]] = target[6:]

    def step(self, action):
        action = np.asarray(action, dtype=np.float32).reshape(12)
        self._last_action = action
        self._apply_action(action)
        if self.perturb.servo_deadband_deg > 0:
            self._apply_deadband()
        m, d = self.model, self.data
        self.arm_contact = False
        self.n_substeps = round((self._step + 1) * self._ticks) - round(self._step * self._ticks)
        for _ in range(self.n_substeps):
            mujoco.mj_step(m, d)
            if self.arm_contacts and not self.arm_contact:
                self.arm_contact = self._arms_touch()
        self.arm_contact_ever |= self.arm_contact
        self._step += 1
        success = self._check_success()
        terminated = bool(success)
        truncated = bool(self._step >= self.max_steps and not terminated)
        obs = self._obs()
        if self._obs_buf is not None:
            self._obs_buf.append(obs)
            obs = _copy_obs(self._obs_buf[0])
        info = self._info(success)
        return obs, float(success), terminated, truncated, info

    def _apply_deadband(self):
        """Servo deadband (stress test): once per 20 Hz control step, every joint whose servo target (true frame)
        is within the deadband of its current TRUE position holds its current position for this step (no reaction
        to the small command); otherwise the commanded target is used."""
        db = np.radians(self.perturb.servo_deadband_deg)
        for s in ("left", "right"):
            ids = self.act_ids[s]
            q = self.data.qpos[self.qadr[s]]
            tgt = self.data.ctrl[ids]
            hold = np.abs(tgt - q) < db
            if hold.any():
                self.data.ctrl[ids] = np.where(hold, q, tgt)
    def _obs(self):
        qm = self.q_measured().astype(np.float32)
        return {"images": self.render_images(),
                "state": {"left_arm": qm[:6].copy(), "right_arm": qm[6:].copy()},
                "prompt": PROMPTS[self.task]}

    def _arms_touch(self):
        if not self.arm_contacts or not self.data.ncon:
            return False
        pairs = self.data.contact.geom
        return bool(np.any(self._arm_ids[pairs[:, 0]] * self._arm_ids[pairs[:, 1]] == -1))

    def _info(self, success):
        return {"success": bool(success), "priv": self.priv_state(), "task": self.task, "seed": self._seed,
                "step": self._step, "arm_contact": self.arm_contact, "arm_contact_ever": self.arm_contact_ever,
                "reset_resamples": self.reset_resamples, "reset_jaw_stop_deg": self.reset_jaw_stop_deg.copy()}

    # ------------------------------------------------------------------ success
    def _cube_released(self, c, con):
        g = self.cube_gid[c]
        for s in ("left", "right"):
            for r in self.robot_gids[s]:
                if (min(r, g), max(r, g)) in con:
                    return False
        return True

    def _resting_on_table(self, c, con):
        pos, _ = self.cube_pose(c)
        da = self.cube_dadr[c]
        v = np.linalg.norm(self.data.qvel[da:da + 3])
        g = self.cube_gid[c]
        on_table = (min(g, self.table_gid), max(g, self.table_gid)) in con
        return on_table and abs(pos[2] - self.cube_half[c]) < 0.004 and v < 0.05

    def _check_success(self) -> bool:
        if self.task == "lift":
            return self.cube_bottom_z("red") >= 0.05
        con = self.contacts()
        if self.task == "stack":
            pr, _ = self.cube_pose("red")
            pg, _ = self.cube_pose("green")
            dxy = np.linalg.norm(pr[:2] - pg[:2])
            dz = pr[2] - pg[2]
            hz = self.cube_half["red"] + self.cube_half["green"]
            da = self.cube_dadr["red"]
            v = np.linalg.norm(self.data.qvel[da:da + 3])
            gr, gg = self.cube_gid["red"], self.cube_gid["green"]
            touching = (min(gr, gg), max(gr, gg)) in con
            ok = (dxy < 0.015 and abs(dz - hz) < 0.004 and touching and self._cube_released("red", con)
                  and self._resting_on_table("green", con) and v < 0.05)
            self._stable = self._stable + 1 if ok else 0
            return self._stable * 20 >= 10 * self.control_hz
        if self.task == "sort":
            pr, _ = self.cube_pose("red")
            pg, _ = self.cube_pose("green")
            ok = (self._inside_target("red", pr, "right") and self._inside_target("green", pg, "left")
                  and self._resting_on_table("red", con) and self._resting_on_table("green", con)
                  and self._cube_released("red", con) and self._cube_released("green", con))
            self._stable = self._stable + 1 if ok else 0
            return self._stable * 20 >= 3 * self.control_hz
        raise ValueError(self.task)

    def _inside_target(self, color, center, box):
        # The full rotated cube must be inside the tape, not only its centre.
        rotation = self.data.xmat[self.cube_bid[color]].reshape(3, 3)
        dx, dy = self.cube_half[color] * np.abs(rotation[:2]).sum(axis=1)
        x0, x1, y0, y1 = L.BOXES[box]
        return x0 + dx <= center[0] <= x1 - dx and y0 + dy <= center[1] <= y1 - dy

    def close(self):
        for r in self._renderers.values():
            try:
                r.close()
            except Exception:
                pass
        self._renderers = {}


def _copy_obs(obs):
    """Copy of an observation dict (latency buffer entries can be returned more than once)."""
    return {"images": {k: v.copy() for k, v in obs["images"].items()},
            "state": {k: v.copy() for k, v in obs["state"].items()},
            "prompt": obs["prompt"]}


def make_env(task: str = "lift", image_size=(96, 128), cameras=CAMERAS, distort_front: bool = True,
             perturb: Optional[PerturbConfig] = None, max_steps: Optional[int] = None, render: bool = True,
             control_hz: int = 20, arm_contacts: Optional[bool] = None):
    """Create the SO-101 tabletop env. image_size=None -> 480x640. render=False skips all rendering (fast)."""
    os.environ.setdefault("MUJOCO_GL", "egl")
    return SO101Env(task=task, image_size=image_size, cameras=cameras, distort_front=distort_front,
                    perturb=perturb, max_steps=max_steps, render=render,
                    control_hz=control_hz, arm_contacts=arm_contacts)
