"""Train-only SO-101 scene sampler. No changes to evaluation conditions."""
from dataclasses import replace
import json
from pathlib import Path

import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from cluster.real_profile import VERSION, training_id
from learn.joint_space import limits
from sim2real.calibration import load_profile
from so101sim import PerturbConfig, SO101Env, layout
from so101sim.expert import ExpertV2, make_expert as base_expert

# Measured reset commands, in degrees and jaw percent, from the V2 console.
V2 = {
    "lift": {"right": (8.16, -89.46, 88.48, 71.62, 7.98, 22.41)},
    "stack": {"right": (3.14, -93.87, 92.35, 71.37, 3.92, 22.72)},
    "sort": {"left": (-4.34, -93.55, 91.68, 70.69, -2.18, 14.37),
             "right": (8.83, -87.42, 89.96, 70.31, 3.60, 22.48)},
}


def load_bank(path, task):
    bank = json.loads(Path(path).read_text())
    if bank["schema"] != VERSION or bank["task"] != task or not bank["records"]:
        raise ValueError("Wrong or empty reset bank")
    seen = set()
    for row in bank["records"]:
        i = row["episode"]
        if type(i) is not int or i in seen or not training_id(task, i):
            raise ValueError(f"Invalid, repeated or held-out episode {i}")
        seen.add(i)
        for key, shape in (("q", (12,)), ("front", (4,)), ("cubes", (1 if task == "lift" else 2, 3))):
            if key == "q" or key in row:
                if np.shape(row[key]) != shape or not np.isfinite(row[key]).all():
                    raise ValueError(f"Invalid {key} in episode {i}")
    return bank["records"]


class CalibratedEnv(SO101Env):
    """Resample whole correlated poses. Randomization streams never consume evaluation seeds."""

    def __init__(self, *, reset_bank, **kwargs):
        self.records = load_bank(reset_bank, kwargs["task"])
        self.profile = load_profile()
        self.bounds = limits(self.profile)
        super().__init__(**kwargs)
        self.base = self.perturb
        self._nom_force = self.model.actuator_forcerange.copy()
        self._nom_priority = self.model.geom_priority.copy()
        self._nom_specular = self.model.mat_specular.copy()

    def reset(self, *, seed=None, options=None):
        if seed is None or options:
            raise ValueError("Use an explicit training seed and no external start pose")
        seed = int(seed)
        # Reverse alternating blocks to decouple strata from the mix parity.
        block, slot = divmod(seed, 10)
        if block % 2:
            slot = 9 - slot
        rng = np.random.default_rng([seed, 917])
        # Visit every recorded pose before the next permutation.
        cycle, idx = divmod(7 * block + min(slot, 6), len(self.records))
        order = np.random.default_rng([cycle, 1723]).permutation(len(self.records))
        self.row = self.records[order[idx]]
        self.source = "recorded" if slot < 7 else ("v2" if slot == 7 else "home")
        # Four paired layouts per ten seeds. Rotate the other six independently
        # so both the console and original HOME see all the harder layouts.
        rank = (slot + block) % 7 if slot < 7 else slot
        modes = ("edge", "uniform", "corner" if self.task == "lift" else "near")
        self.layout_mode = "recorded" if rank < 4 else modes[(rank + block // 2) % 3]
        if self.layout_mode == "recorded" and "cubes" not in self.row:
            self.layout_mode = "uniform"
        self._appearance_rng = np.random.default_rng([seed, 918])
        self._previous_rgb = None
        self._frame_repeats = 0
        self._simulate_drop = self.source != "home" and rng.random() < .25
        self._soft_focus = self.source != "home" and rng.random() < .25
        self._gamma = float(rng.uniform(.88, 1.15)) if self.source != "home" else 1.
        self._lut = np.rint(255 * np.power(np.arange(256) / 255., self._gamma)).astype(np.uint8)
        self.perturb = replace(self.base,
            servo_deadband_deg=float(rng.uniform(.1, .55)) if rng.random() < .5 else 0.,
            obs_latency_steps=int(rng.choice([0, 1, 2], p=[.55, .35, .10])),
            wrist_cam_trans=.002 if self.source != "home" else 0.,
            wrist_cam_rot_deg=1.5 if self.source != "home" else 0.)
        self.domain = dict(source=self.source, layout=self.layout_mode,
                           episode=self.row["episode"] if self.source == "recorded" else None,
                           latency_steps=self.perturb.obs_latency_steps, deadband_deg=self.perturb.servo_deadband_deg,
                           gamma=self._gamma, soft_focus=self._soft_focus, repeat_enabled=self._simulate_drop)
        start = {}
        correction = []
        if self.source != "home":
            for side, home in V2[self.task].items():
                sl = slice(0, 6) if side == "left" else slice(6, 12)
                if self.source == "recorded":
                    q = np.array(self.row["q"][sl])
                    q[:5] += np.deg2rad(rng.uniform(-1, 1, 5))
                else:
                    q = self.profile.arms[side].to_ik(home)
                start[side] = np.clip(q, self.bounds[0][sl], self.bounds[1][sl])
                correction.extend(np.abs(start[side]-q))
        self.domain["projection_deg"] = float(np.rad2deg(max(correction, default=0.)))
        self._start = start
        obs, info = super().reset(seed=seed, options={"start_state": start})
        if self.arm_contact or any(self._on_table(s) or info["priv"][f"{s}_touch_{c}"]
                                   for s in self.qadr for c in self.active_cubes):
            raise ValueError("Reset still in contact after settling")
        self.domain["resamples"] = self.reset_resamples
        self.domain["xy"] = [self.cube_pose(c)[0][:2].tolist() for c in self.active_cubes]
        return obs, info

    def _on_table(self, side):
        return any(self.table_gid in pair and self.robot_gids[side].intersection(pair)
                   for pair in self.contacts())

    def _clear_table(self):
        """Resolve a projected start that would put the jaw through the table.

        This only changes the simulated episode before settling. The physical
        console and raw held-out observations never use these adjustments.
        """
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        for side, q in self._start.items():
            sl = slice(6, 12) if side == "right" else slice(0, 6)
            offset = self.joint_offset[sl]
            # Raising the forearm in 1 degree increments preserves the wrist
            # and the other arm's recorded configuration.
            for degrees in range(16):
                d.qpos[self.qadr[side]] = q - offset
                mujoco.mj_forward(m, d)
                if not self._on_table(side) and all(
                        mujoco.mj_geomDistance(m, d, g, self.table_gid, .01, None) >= .002
                        for g in self.pad_gid[side]):
                    self.domain[side + "_clearance_adjustment_deg"] = degrees
                    break
                q[2] -= np.deg2rad(1.)
            else:
                raise ValueError(f"Could not clear the table at {side} reset")

    def _apply_perturb_extra(self, rng):
        super()._apply_perturb_extra(rng)
        m = self.model
        m.actuator_forcerange[:] = self._nom_force
        m.geom_priority[:] = self._nom_priority
        m.mat_specular[:] = self._nom_specular
        # These are sensitivity ranges around the course defaults, not measured material constants.
        vary = self.source != "home"
        for color, bid in self.cube_bid.items():
            mass = layout.CUBE_MASS * (rng.uniform(.8, 1.2) if vary else 1.)
            m.body_mass[bid] = mass
            m.body_inertia[bid, :] = mass * (2 * self.cube_half[color]) ** 2 / 6
            self.domain[color + "_kg"] = float(mass)
        for side, pads in self.pad_gid.items():
            # With equal priority MuJoCo takes the larger friction. Let the jaw
            # determine the actual pad contact, separately from sliding on the table.
            mu = float(rng.uniform(.75, 1.45)) if vary else 1.2
            if vary:
                m.geom_priority[list(pads)] = 1
            m.geom_friction[list(pads), 0] = mu
            aid = self.act_ids[side][-1]
            m.actuator_forcerange[aid] *= rng.uniform(.82, 1.12) if vary else 1.
            self.domain[side + "_pad_mu"] = mu
            self.domain[side + "_jaw_force"] = float(m.actuator_forcerange[aid, 1])
        if vary:
            m.mat_specular[self._mat_ids] *= rng.uniform(.55, 1.7, len(self._mat_ids))
        if self.source == "recorded":
            for name in ("red", "green", "table"):
                rgb = self.row.get("rgb", {}).get(name)
                if rgb is None:
                    continue
                mat = m.material(name).id
                jitter = m.mat_rgba[mat, :3] - self._nom["mat_rgba"][mat, :3]
                target = np.asarray(rgb, dtype=float) / 255.
                if target.shape != (3,) or not np.all((target >= 0) & (target <= 1)):
                    raise ValueError("Invalid RGB in reset bank")
                m.mat_rgba[mat, :3] = np.clip(target + .55 * jitter, 0, 1)
        # Keep the randomized camera jitter, centred on the fitted tape grid.
        cid = self.front_cid
        if self.source == "recorded" and "front" in self.row:
            *xyz, yaw = self.row["front"]
            m.cam_pos[cid] += np.array(xyz) - self._nom["cam_pos"][cid]
            original = Rotation.from_quat(np.roll(m.cam_quat[cid], -1))
            pose = Rotation.from_euler("z", yaw, degrees=True) * original
            m.cam_quat[cid] = np.roll(pose.as_quat(), 1)
        self.domain["front_xyz"] = m.cam_pos[cid].tolist()
        # Recompute derived inertial constants before the environment resets MjData.
        mujoco.mj_setConst(m, self.data)
        self._clear_table()

    def _sample_init(self, rng):
        if self.layout_mode == "uniform":
            return super()._sample_init(rng)
        box = "middle" if self.task == "sort" else "right"
        x0, x1, y0, y1 = layout.BOXES[box]
        names = ("red",) if self.task == "lift" else ("red", "green")
        for _ in range(256):
            positions, angles, radii = [], [], []
            for i, name in enumerate(names):
                yaw = rng.uniform(-np.pi / 4, np.pi / 4)
                if self.layout_mode == "recorded":
                    x, y, estimated = self.row["cubes"][i]
                    yaw = (estimated + rng.normal(0, .06) + np.pi/4) % (np.pi/2) - np.pi/4
                h = self.cube_half[name]
                margin = h * (abs(np.cos(yaw)) + abs(np.sin(yaw))) + .001
                lower = np.array([x0, y0]) + margin
                upper = np.array([x1, y1]) - margin
                pos = rng.uniform(lower, upper)
                if self.layout_mode == "recorded":
                    pos = np.clip([x, y] + rng.normal(0, .004, 2), lower, upper)
                elif self.layout_mode == "edge" and i == 0:
                    k = rng.integers(2)
                    pos[k] = rng.choice([lower[k], upper[k]]) + rng.uniform(-.005, .005)
                    pos = np.clip(pos, lower, upper)
                elif self.layout_mode == "corner":
                    pos = np.where(rng.random(2) < .5, lower, upper) + rng.uniform(-.008, .008, 2)
                    pos = np.clip(pos, lower, upper)
                elif self.layout_mode == "near" and i == 1:
                    a = rng.uniform(-np.pi, np.pi)
                    distance = radii[0] + np.sqrt(2) * h + rng.uniform(.002, .017)
                    pos = positions[0] + distance * np.array([np.cos(a), np.sin(a)])
                if np.any(pos < lower) or np.any(pos > upper):
                    break
                positions.append(pos)
                angles.append(yaw)
                radii.append(np.sqrt(2) * h)
            if len(positions) < len(names):
                continue
            if len(positions) == 2 and np.linalg.norm(positions[0]-positions[1]) < sum(radii) + .001:
                continue
            return (positions[0], positions[1] if len(positions) == 2 else None,
                    angles[0], angles[1] if len(angles) == 2 else 0., rng.uniform(-.03, .03, 12))
        raise ValueError("No non-overlapping layout for this reset")

    def render_images(self):
        images = super().render_images()
        if not self.do_render or self.source == "home":
            return images
        # The camera may freeze for one tick while joints continue reporting.
        if self._simulate_drop and self._previous_rgb is not None and self._appearance_rng.random() < .025:
            self._frame_repeats += 1
            images, self._previous_rgb = self._previous_rgb, None
            return images
        for cam, image in images.items():
            image = cv2.LUT(image, self._lut)
            images[cam] = cv2.GaussianBlur(image, (5, 5), 1.) if self._soft_focus else image
        if self._simulate_drop:
            self._previous_rgb = {c: img.copy() for c, img in images.items()}
        return images

    def episode_metadata(self):
        return dict(self.domain, repeated_frames=self._frame_repeats)


def make_env(**kwargs):
    return CalibratedEnv(**kwargs)


class SortTeacher(ExpertV2):
    """Match the deployment handover and the rotated Sort footprint criterion."""

    def _placed(self, priv, c, place):
        pos, half = priv[c + "_pos"], priv[c + "_half"]
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, priv[c + "_quat"])
        dx, dy = half * np.abs(rotation.reshape(3, 3)[:2]).sum(axis=1)
        x0, x1, y0, y1 = layout.BOXES["right" if c == "red" else "left"]
        return (x0+dx <= pos[0] <= x1-dx and y0+dy <= pos[1] <= y1-dy
                and pos[2] < half + .004)

    def _left_may_go(self, priv):
        if priv["left_grasp_green"]:
            return True
        return (self._placed(priv, "red", None) and not priv["right_touch_red"]
                and priv["right_ee_pos"][1] < layout.BOXES["middle"][2] - .02)


def make_expert(task, variant="v1"):
    if variant == "handover":
        if task != "sort":
            raise ValueError("Handover requires Sort")
        return SortTeacher(task)
    return base_expert(task, variant=variant)
