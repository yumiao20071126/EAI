"""Tiny mock of the so101sim SPEC API (make_env / make_expert / PerturbConfig) for unit tests.

A fake right arm moves an end effector with linear "FK"; a red cube can be grasped and lifted.
Images are cheap cv2 drawings (top-down front view, ee-centred wrist view). Only for pipeline tests.
"""
from __future__ import annotations

import dataclasses
from typing import Optional, Tuple

import gymnasium as gym
import numpy as np

HOME = np.array([0.0, -0.5, 0.5, 0.0, 0.0, 0.8], np.float32)


@dataclasses.dataclass
class PerturbConfig:
    enabled: bool = False

    @classmethod
    def none(cls):
        return cls(False)

    @classmethod
    def real(cls):
        return cls(True)

    @classmethod
    def hard(cls):  # mock stand-in for so101sim's eval-only stress test
        return cls(True)


def _fk(q):  # right arm joints -> ee xyz
    return np.array([0.25 + 0.15 * q[1], 0.48 + 0.15 * q[0], 0.10 + 0.08 * q[2]], np.float64)


def _ik(p):
    q = np.zeros(3)
    q[1] = (p[0] - 0.25) / 0.15
    q[0] = (p[1] - 0.48) / 0.15
    q[2] = (p[2] - 0.10) / 0.08
    return q


class MockEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, task="lift", image_size=(96, 128), cameras=("front", "left_wrist", "right_wrist"),
                 distort_front=True, perturb=None, max_steps=None):
        self.task = task
        self.hw = tuple(image_size) if image_size is not None else (480, 640)
        self.cameras = tuple(cameras)
        self.perturb = perturb or PerturbConfig.none()
        self.max_steps = max_steps or {"lift": 300, "stack": 400, "sort": 600}[task]
        H, W = self.hw
        self.observation_space = gym.spaces.Dict({
            "images": gym.spaces.Dict({c: gym.spaces.Box(0, 255, (H, W, 3), np.uint8) for c in self.cameras}),
            "state": gym.spaces.Dict({k: gym.spaces.Box(-np.inf, np.inf, (6,), np.float32) for k in ("left_arm", "right_arm")}),
        })
        self.action_space = gym.spaces.Box(-np.inf, np.inf, (12,), np.float32)

    # -- sim
    def reset(self, *, seed: Optional[int] = None, options=None):
        super().reset(seed=seed)
        rng = np.random.default_rng(seed)
        self.q = np.concatenate([HOME, HOME]).astype(np.float64)
        self.cube = np.array([rng.uniform(0.19, 0.31), rng.uniform(0.42, 0.54), 0.015])
        self.attached = False
        self.t = 0
        if self.perturb.enabled:
            self.bias = rng.uniform(-0.03, 0.03, 12)
            self.gain = rng.uniform(0.8, 1.2)
            self.color_jit = rng.uniform(-30, 30, 3)
        else:
            self.bias = np.zeros(12)
            self.gain = 1.0
            self.color_jit = np.zeros(3)
        self._success = False
        return self._obs(), self._info()

    def step(self, action):
        a = np.asarray(action, np.float64).reshape(12)
        self.q += 0.35 * self.gain * (a - self.q)
        self.q[5] = np.clip(self.q[5], 0, 1)
        self.q[11] = np.clip(self.q[11], 0, 1)
        qr = self.q[6:12]
        ee = _fk(qr)
        ee[2] = max(ee[2], 0.012)
        grip = qr[5]
        if not self.attached:
            if grip < 0.3 and np.linalg.norm(ee[:2] - self.cube[:2]) < 0.012 and abs(ee[2] - self.cube[2]) < 0.012:
                self.attached = True
        elif grip > 0.5:
            self.attached = False
        if self.attached:
            self.cube = ee.copy()
        else:
            self.cube[2] = 0.015
        self.t += 1
        self._success = bool(self.cube[2] - 0.015 >= 0.05)
        terminated = self._success
        truncated = self.t >= self.max_steps
        return self._obs(), 0.0, terminated, truncated, self._info()

    def priv_state(self):
        return {"red_pos": self.cube.astype(np.float32), "red_quat": np.array([1, 0, 0, 0], np.float32),
                "right_ee_pos": _fk(self.q[6:12]).astype(np.float32), "right_grasp_red": bool(self.attached),
                "active_cubes": ("red",)}

    def _info(self):
        return {"success": self._success, "priv": self.priv_state()}

    # -- rendering
    def _obs(self):
        import cv2
        H, W = self.hw
        s = W / 128.0
        imgs = {}
        jit = self.color_jit
        red = tuple(int(np.clip(v, 0, 255)) for v in (220 + jit[0], 30 + jit[1], 30 + jit[2]))
        ee = _fk(self.q[6:12])
        if "front" in self.cameras:
            img = np.full((H, W, 3), 150, np.uint8)
            u, v = int(self.cube[1] / 0.632 * W), int(self.cube[0] / 0.45 * H)
            r = max(1, int(3 * s * (1 + 3 * (self.cube[2] - 0.015))))
            cv2.rectangle(img, (u - r, v - r), (u + r, v + r), red, -1)
            ue, ve = int(ee[1] / 0.632 * W), int(ee[0] / 0.45 * H)
            cv2.circle(img, (ue, ve), max(1, int((2 + 20 * ee[2]) * s)), (40, 40, 200), 1 if self.q[11] > 0.5 else -1)
            imgs["front"] = img
        for cam in ("left_wrist", "right_wrist"):
            if cam not in self.cameras:
                continue
            img = np.full((H, W, 3), 90, np.uint8)
            if cam == "right_wrist":
                d = (self.cube - ee)
                zoom = 1.0 / max(0.03, ee[2] - self.cube[2] + 0.03)
                u = int(W / 2 + d[1] * zoom * 40 * s)
                v = int(H / 2 + d[0] * zoom * 40 * s)
                r = int(np.clip(0.015 * zoom * 40 * s, 1, W))
                cv2.rectangle(img, (u - r, v - r), (u + r, v + r), red, -1)
                g = int(W / 2 * (0.3 + 0.7 * self.q[11]))
                cv2.line(img, (W // 2 - g, H - 1), (W // 2 - g, H - 10), (200, 200, 200), 2)
                cv2.line(img, (W // 2 + g, H - 1), (W // 2 + g, H - 10), (200, 200, 200), 2)
            imgs[cam] = img
        if self.perturb.enabled:
            for k in imgs:
                n = self.np_random.normal(0, 3, imgs[k].shape)
                imgs[k] = np.clip(imgs[k] + n, 0, 255).astype(np.uint8)
        state = (self.q + self.bias).astype(np.float32)
        return {"images": imgs, "state": {"left_arm": state[:6].copy(), "right_arm": state[6:].copy()},
                "prompt": f"{self.task} the red cube"}


def make_env(task="lift", image_size=(96, 128), cameras=("front", "left_wrist", "right_wrist"), distort_front=True,
             perturb=None, max_steps=None):
    return MockEnv(task, image_size, cameras, distort_front, perturb, max_steps)


class MockExpert:
    """Reactive: phase is re-derived from the current (true) state every call."""

    def __init__(self, task="lift"):
        self.task = task

    def reset(self, env):
        pass

    def act(self, env):
        e = env.unwrapped
        q = e.q
        qr = q[6:12]
        ee = _fk(qr)
        cube = e.cube
        grip = qr[5]
        target_grip = 1.0
        if e.attached:
            tgt = np.array([cube[0], cube[1], 0.15])
            target_grip = 0.0
        else:
            dxy = np.linalg.norm(ee[:2] - cube[:2])
            if grip < 0.5 and ee[2] < 0.05 and dxy > 0.012:
                tgt, target_grip = ee.copy(), 1.0  # failed grasp -> reopen
            elif dxy > 0.008:
                tgt = np.array([cube[0], cube[1], 0.06])
            elif ee[2] > cube[2] + 0.006:
                tgt = np.array([cube[0], cube[1], cube[2]])
            else:
                tgt, target_grip = np.array([cube[0], cube[1], cube[2]]), 0.0
        # bounded step in task space
        d = tgt - ee
        n = np.linalg.norm(d)
        if n > 0.02:
            d = d / n * 0.02
        qa = _ik(ee + d)
        act = np.concatenate([HOME, HOME]).astype(np.float64)
        act[6:9] = qa
        act[9:11] = qr[3:5]
        act[11] = target_grip
        # account for the calibration bias in the *reported* state frame (actions are in the robot frame)
        act = act - e.bias * 0  # mock: servo frame == true frame
        return act.astype(np.float32)


def make_expert(task="lift"):
    return MockExpert(task)
