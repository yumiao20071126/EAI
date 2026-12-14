"""LearnedPolicy: checkpoint -> course-compatible policy (reset(); get_action(obs) -> float32[h, 12]).

obs = {"images": {cam: uint8[H,W,3]}, "state": {"left_arm": [6], "right_arm": [6]}, "prompt": str}
Images may be full resolution (480x640) or already reduced; they are resized internally (cv2.INTER_AREA).

Execution modes:
  temporal_ensemble=False: predict a K-step chunk and return its first n_exec actions (dummy_eval executes them all).
  temporal_ensemble=True : query every step, return ONE action = weighted average of all still-valid chunk predictions
                           for the current step (ACT-style, weights exp(-te_m * i), i=0 is the oldest; te_window
                           limits how old a prediction may be).
For per-step control loops (e.g. DAgger mixing) use step(obs) -> float32[12] which applies the same semantics.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch

from learn.common import TASKS, obs_state, resize_image, task_from_prompt
from learn.dataset import from_rel


class LearnedPolicy:
    def __init__(self, ckpt: str, device: str = "cpu", n_exec: Optional[int] = None,
                 temporal_ensemble: Optional[bool] = None, te_m: float = 0.1, te_window: Optional[int] = None,
                 num_threads: Optional[int] = None,
                 task: Optional[str] = None, use_ema: bool = True):
        from learn.train import build_model_from_ckpt, load_checkpoint
        if num_threads:
            torch.set_num_threads(num_threads)
        ck = load_checkpoint(ckpt)
        self.model, self.norm = build_model_from_ckpt(ck, use_ema=use_ema)
        self.device = torch.device(device)
        self.model.to(self.device).eval()
        self.mcfg = self.model.cfg
        self.K = self.mcfg.chunk
        self.cameras: Tuple[str, ...] = tuple(self.mcfg.cameras)
        self.image_size: Tuple[int, int] = tuple(self.mcfg.image_size)
        d = ck.get("policy_defaults", {})
        self.n_exec = int(n_exec or d.get("n_exec", 1))
        self.n_exec = max(1, min(self.n_exec, self.K))
        self.temporal_ensemble = bool(d.get("temporal_ensemble", False) if temporal_ensemble is None else temporal_ensemble)
        self.te_m = te_m                       # >0: older predictions weigh more (ACT); <0: newer weigh more
        self.te_window = int(te_window or self.K)  # only ensemble predictions made in the last te_window steps
        self.default_task = task
        self.ckpt_path = str(ckpt)
        self.meta = ck.get("meta", {})
        self.joint_targets = self.meta.get("joint_targets", "original")
        if self.joint_targets not in ("original", "bounded", "motion"):
            raise ValueError("Unknown checkpoint joint target convention")
        self.corrected = self.joint_targets != "original"
        self.right_only = self.meta.get("right_only", False)
        self.bounds = None
        if self.corrected:
            from learn.joint_space import limits
            self.bounds = limits()
        self.reset()

    # ------------------------------------------------------------------ interface
    def reset(self, **kwargs):
        self._queue: List[np.ndarray] = []
        self._te: List[Tuple[int, np.ndarray]] = []
        self._t = 0
        self._issued = None
        self.diagnostics = {"chunks": 0, "projected_targets": 0, "outside_before": 0}

    def get_action(self, obs: Dict) -> np.ndarray:
        if self.temporal_ensemble:
            actions = self._te_step(obs)[None]
        else:
            actions = self.predict_chunk(obs)[: self.n_exec].copy()
        self._issued = actions[-1].copy()
        return actions

    def step(self, obs: Dict) -> np.ndarray:
        if self.temporal_ensemble:
            action = self._te_step(obs)
        else:
            if not self._queue:
                self._queue = list(self.predict_chunk(obs)[: self.n_exec])
            action = self._queue.pop(0)
        self._issued = action.copy()
        return action

    def record_override(self, action):
        """A teacher or IK controller replaced the proposal; discard stale plans."""
        self._issued = np.asarray(action, dtype=np.float32).reshape(12).copy()
        self._queue.clear()
        self._te.clear()
        self._t = 0

    # ------------------------------------------------------------------ internals
    def _images(self, obs: Dict) -> np.ndarray:
        ims = obs["images"]
        out = []
        for c in self.cameras:
            img = ims.get(c)
            if img is None and c.endswith("wrist") and "wrist" in ims:  # single-arm course format
                img = ims["wrist"]
            if img is None:
                raise KeyError(f"camera {c} missing from obs (have {list(ims.keys())})")
            out.append(resize_image(np.asarray(img), self.image_size))
        return np.stack(out)  # V,H,W,3

    @torch.no_grad()
    def predict_chunk(self, obs: Dict) -> np.ndarray:
        """Absolute joint targets float32[K, 12]."""
        imgs = torch.from_numpy(self._images(obs)).to(self.device).permute(0, 3, 1, 2).unsqueeze(0).float().div_(255.0)
        measured = obs_state(obs)
        state = measured
        if self.corrected:
            from learn.joint_space import INACTIVE, project
            state = project(measured, self.bounds)
            if self.right_only:
                state[:6] = INACTIVE
        s = torch.from_numpy(state).to(self.device).unsqueeze(0)
        task = task_from_prompt(obs.get("prompt"), self.default_task) or self.default_task or "lift"
        tid = torch.tensor([TASKS.index(task) if task in TASKS else 0], device=self.device)
        o = self.model(imgs, self.norm.norm(s, "state"), tid)
        rel = self.norm.unnorm(o["action"], "act")
        targets = from_rel(rel, s)[0].cpu().numpy().astype(np.float32)
        if self.corrected:
            from learn.joint_space import bounded_chunk
            limited = bounded_chunk(targets, measured, self.right_only, previous=self._issued, bounds=self.bounds)
            active = slice(6, None) if self.right_only else slice(None)
            sl = (slice(0, self.n_exec), active)
            lo, hi = self.bounds
            self.diagnostics["chunks"] += 1
            self.diagnostics["outside_before"] += int(np.any(
                (targets[sl] < lo[active]) | (targets[sl] > hi[active]), axis=1).sum())
            self.diagnostics["projected_targets"] += int(np.any(
                np.abs(limited[sl] - targets[sl]) > 1e-5, axis=1).sum())
            return limited
        if self.right_only:
            targets[:, :6] = s[0, :6].cpu().numpy()
        return targets

    def _te_step(self, obs: Dict) -> np.ndarray:
        chunk = self.predict_chunk(obs)
        self._te.append((self._t, chunk))
        self._te = [(t0, c) for t0, c in self._te if self._t - t0 < min(self.K, self.te_window)]
        preds = np.stack([c[self._t - t0] for t0, c in self._te])  # oldest first
        w = np.exp(-self.te_m * np.arange(len(preds)))
        a = (w[:, None] * preds).sum(0) / w.sum()
        self._t += 1
        if self.corrected:
            from learn.joint_space import bounded_chunk
            return bounded_chunk(a[None], obs_state(obs), self.right_only,
                                 previous=self._issued, bounds=self.bounds)[0]
        return a.astype(np.float32)
