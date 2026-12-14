"""Chunked imitation dataset over collected episodes + normalization + on-the-fly image augmentation.

Sample i = frame t of some episode:
  images  uint8 [V,3,H,W]       (JPEG decoded per batch -> low RAM)
  state   float [12]            measured joints at t
  target  float [K,12]          RELATIVE expert actions for t..t+K-1 (padded with the last action at episode end):
                                arm joints: a_{t+k} - s_t ; gripper: absolute a_{t+k}
  pad     bool  [K]             True where t+k is beyond the episode end
  aux     float [A]             privileged features at t (cube poses ...) for an optional auxiliary loss
  task    int                   index into TASKS
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from learn.common import ARM_MASK, TASKS, decode_jpeg, resize_image

_ARM_MASK_T = torch.tensor(ARM_MASK)


# ----------------------------------------------------------------------------- action representation
def to_rel(actions_abs, state):
    """actions_abs [..., K, 12], state [..., 12] -> relative representation (arm delta, gripper absolute)."""
    if isinstance(actions_abs, torch.Tensor):
        m = _ARM_MASK_T.to(actions_abs.device)
        return torch.where(m, actions_abs - state.unsqueeze(-2), actions_abs)
    return np.where(ARM_MASK, actions_abs - np.expand_dims(state, -2), actions_abs).astype(np.float32)


def from_rel(rel, state):
    if isinstance(rel, torch.Tensor):
        m = _ARM_MASK_T.to(rel.device)
        return torch.where(m, rel + state.unsqueeze(-2), rel)
    return np.where(ARM_MASK, rel + np.expand_dims(state, -2), rel).astype(np.float32)


class Normalizer:
    """mean/std for state [12], relative action chunk [K,12], aux [A]."""

    def __init__(self, d: Dict[str, np.ndarray]):
        self.d = {k: np.asarray(v, np.float32) for k, v in d.items()}
        self._t: Dict[Tuple[str, str], torch.Tensor] = {}

    def to_dict(self):
        return {k: v.copy() for k, v in self.d.items()}

    def _get(self, key: str, device) -> torch.Tensor:
        k = (key, str(device))
        if k not in self._t:
            self._t[k] = torch.as_tensor(self.d[key], device=device)
        return self._t[k]

    def norm(self, x: torch.Tensor, name: str) -> torch.Tensor:
        return (x - self._get(name + "_mean", x.device)) / self._get(name + "_std", x.device)

    def unnorm(self, x: torch.Tensor, name: str) -> torch.Tensor:
        return x * self._get(name + "_std", x.device) + self._get(name + "_mean", x.device)

    @staticmethod
    def compute(state: np.ndarray, rel: np.ndarray, aux: Optional[np.ndarray],
                state_floor=0.02, arm_floor=0.01, grip_floor=0.02, aux_floor=0.005, valid=None) -> "Normalizer":
        d = {"state_mean": state.mean(0), "state_std": np.maximum(state.std(0), state_floor)}
        floor = np.where(ARM_MASK, arm_floor, grip_floor).astype(np.float32)
        if valid is None:
            means, stds = rel.mean(0), rel.std(0)
        else:
            # A horizon with no valid supervision uses first-step statistics.
            slots = [rel[mask, k] if mask.any() else rel[:, 0] for k, mask in enumerate(valid.T)]
            means = np.stack([values.mean(0) for values in slots])
            stds = np.stack([values.std(0) for values in slots])
        d["act_mean"] = means
        d["act_std"] = np.maximum(stds, floor[None])
        if aux is not None and aux.shape[1] > 0:
            d["aux_mean"] = aux.mean(0)
            d["aux_std"] = np.maximum(aux.std(0), aux_floor)
        return Normalizer(d)


# ----------------------------------------------------------------------------- dataset
@dataclasses.dataclass
class DataConfig:
    cameras: Optional[Tuple[str, ...]] = None   # None -> cameras stored in the first episode
    chunk: int = 10
    # Existing runs retain their original conventions. Corrections are
    # episode-local and applied before both normalization and chunk assembly.
    joint_targets: Literal["original", "bounded", "motion"] = "original"
    # Full training bank (including IDs whose synthetic attempts were filtered).
    # Same IDs across warm starts keep a recording and all its variants together.
    recording_bank: Tuple[int, ...] = ()
    exclude_padding: bool = False
    executed_anchors: bool = False
    image_size: Optional[Tuple[int, int]] = None  # resize stored images to this (None = as stored)
    drop_failed_demos: bool = True               # drop unsuccessful episodes collected by expert/dart actors
    drop_failed_all: bool = False                # drop ALL unsuccessful episodes (not recommended for DAgger)
    # auxiliary (privileged) regression targets, matched by key prefix against info["priv"]; None -> all keys, () -> none
    aux_keys: Optional[Tuple[str, ...]] = ("red_pos", "green_pos", "left_ee_pos", "right_ee_pos",
                                           "left_grasp", "right_grasp")
    max_episodes_per_dir: Optional[int] = None
    frame_stride: int = 1                        # use every n-th frame as a sample (targets still dense)
    decode_threads: int = 4
    # how chunk targets for k>=1 are formed (k=0 is always the expert label at s_t):
    #  realized     : a_{t+k} - s_t (standard; on student rollouts this embeds the student's own executed motion)
    #  mask_student : realized, but chunk elements whose window [t, t+k-1] contains a student-executed step get
    #                 zero loss weight (only exact labels are trained; DART-noise steps count as expert steps)
    #  integrated   : sum_{j<=k} (a_{t+j} - s_{t+j}) (sum of expert deltas; independent of executed actions,
    #                 but leads the realized motion by the servo tracking lag)
    chunk_target: Literal["realized", "mask_student", "integrated"] = "mask_student"


class ChunkDataset:
    def __init__(self, dirs: Sequence[str], cfg: DataConfig = DataConfig(), verbose: bool = True):
        self.cfg = cfg
        if cfg.executed_anchors and (cfg.joint_targets == "original" or cfg.chunk_target != "mask_student"):
            raise ValueError("Executed anchors require bounded targets and student-window masking")
        if cfg.joint_targets != "original" and cfg.chunk_target == "integrated":
            raise ValueError("Integrated deltas bypass the bounded absolute trajectory")
        files: List[Path] = []
        for d in dirs:
            fs = sorted(Path(d).glob("ep_*.npz"))
            if cfg.max_episodes_per_dir:
                fs = fs[: cfg.max_episodes_per_dir]
            files += fs
        if not files:
            raise FileNotFoundError(f"no episodes in {list(dirs)}")
        self.cameras: Tuple[str, ...] = tuple(cfg.cameras) if cfg.cameras else None
        self.ep_imgs: List[Dict[str, Tuple[str, np.ndarray, Optional[np.ndarray]]]] = []
        states, acts, auxs, ep_ids, ts, tasks, lens, srcs = [], [], [], [], [], [], [], []
        self.ep_meta: List[Dict] = []
        self.aux_keys: Optional[List[str]] = None
        self.aux_slices: Dict[str, slice] = {}
        n_drop = 0
        for f in files:
            with np.load(f) as z:
                actor = str(z["actor"]) if "actor" in z else "expert"
                succ = bool(z["success"])
                # Do not teach successful but colliding demonstrations. Keep
                # student rollouts for DAgger recovery supervision.
                if (cfg.joint_targets != "original" and actor in ("expert", "dart")
                        and bool(z.get("arm_contact", False))):
                    n_drop += 1
                    continue
                if (not succ) and (cfg.drop_failed_all or (cfg.drop_failed_demos and actor in ("expert", "dart"))):
                    n_drop += 1
                    continue
                stored = [str(c) for c in z["cameras"]]
                if self.cameras is None:
                    self.cameras = tuple(stored)
                missing = [c for c in self.cameras if c not in stored]
                if missing:
                    raise ValueError(f"{f} lacks cameras {missing}")
                T = int(z["steps"])
                imgs = {}
                for c in self.cameras:
                    if f"jpg_{c}" in z:
                        imgs[c] = ("jpg", z[f"jpg_{c}"], z[f"jpg_{c}_off"])
                    else:
                        imgs[c] = ("raw", z[f"img_{c}"], None)
                st = z["state"].astype(np.float32)
                ea = z["expert_action"].astype(np.float32)
                if T < 1 or st.shape != (T, 12) or ea.shape != st.shape:
                    raise ValueError(f"Invalid episode length or joint shape in {f}")
                if not np.isfinite(st).all() or not np.isfinite(ea).all():
                    raise ValueError(f"Non-finite observations or labels in {f}")
                if cfg.joint_targets != "original":
                    from learn.joint_space import corrected_episode, rollout_labels
                    if cfg.joint_targets not in ("bounded", "motion"):
                        raise ValueError("Unknown joint target representation")
                    if cfg.executed_anchors and actor in ("student", "mixture"):
                        if "src" not in z or "action" not in z:
                            raise ValueError(f"Missing DAgger execution history in {f}")
                        st, ea = rollout_labels(st, ea, z["action"], str(z["task"]))
                    else:
                        st, ea = corrected_episode(st, ea, str(z["task"]),
                                                   use_motion=actor == "real" and cfg.joint_targets == "motion")
                src = z["src"].astype(np.int64) if "src" in z else np.zeros(T, np.int64)
                aux = self._select_aux(z, T)
                task = str(z["task"])
                if task not in TASKS or src.shape != (T,) or not np.isin(src, (0, 1)).all():
                    raise ValueError(f"Invalid task or source flags in {f}")
                recording = int(z["seed"]) if actor == "real" else None
                if cfg.recording_bank and actor != "real":
                    domain = json.loads(str(z["domain_json"]))
                    if domain["source"] == "recorded":
                        recording = domain["episode"]
                        if type(recording) is not int:
                            raise ValueError(f"Missing source episode in {f}")
                if cfg.recording_bank and recording is not None and recording not in cfg.recording_bank:
                    raise ValueError(f"Recording {recording} outside the training bank in {f}")
                self.ep_meta.append({"file": str(f), "T": T, "success": succ, "actor": actor, "task": task,
                                     "seed": int(z["seed"]), "recording": recording})
            e = len(self.ep_imgs)
            self.ep_imgs.append(imgs)
            states.append(st)
            acts.append(ea)
            srcs.append(src)
            auxs.append(aux)
            ep_ids.append(np.full(T, e, np.int64))
            ts.append(np.arange(T))
            tasks.append(np.full(T, TASKS.index(task) if task in TASKS else 0, np.int64))
            lens.append(T)
        if not lens:
            raise ValueError("all episodes were filtered out")
        self.states = np.concatenate(states)
        self.actions = np.concatenate(acts)
        self.reachable = np.ones(len(self.states), dtype=bool)
        if cfg.joint_targets != "original":
            from learn.joint_space import reachable_targets
            # A fast recorded jump can put the frame's tracking interval and
            # the previous command's slew interval entirely out of overlap.
            # Preserve the timeline, but never teach the resulting lag as a goal.
            self.reachable = reachable_targets(self.states, self.actions)
        self.aux = np.concatenate(auxs) if auxs[0] is not None else np.zeros((len(self.states), 0), np.float32)
        self.ep_id = np.concatenate(ep_ids)
        self.real = np.array([e["actor"] == "real" for e in self.ep_meta], dtype=bool)[self.ep_id]
        self.t = np.concatenate(ts)
        self.task = np.concatenate(tasks)
        self.ep_len = np.asarray(lens)
        self.ep_start = np.concatenate([[0], np.cumsum(lens)[:-1]])
        K = cfg.chunk
        tk = self.t[:, None] + np.arange(K)[None]
        T_ep = self.ep_len[self.ep_id][:, None]
        self.pad = tk >= T_ep
        self.chunk_idx = self.ep_start[self.ep_id][:, None] + np.minimum(tk, T_ep - 1)
        # student-executed steps inside the window [t, t+k-1] (for k>=1)
        self.src = np.concatenate(srcs)
        cum = np.concatenate([np.cumsum(x) for x in srcs])          # within-episode inclusive cumsum
        prev = cum - self.src                                        # count before t
        self.student_win = np.zeros_like(self.pad)
        if K > 1:
            self.student_win[:, 1:] = (cum[self.chunk_idx[:, :-1]] - prev[:, None]) > 0
        # within-episode cumulative expert deltas (for 'integrated' targets)
        d = np.where(ARM_MASK, self.actions - self.states, 0.0)
        cd = np.concatenate([np.cumsum(d[s:s + n], 0) for s, n in zip(self.ep_start, self.ep_len)])
        self._cd, self._d = cd.astype(np.float64), d.astype(np.float64)
        stored_hw = self._peek_hw()
        self.image_size = tuple(cfg.image_size) if cfg.image_size else stored_hw
        self.sample_idx = np.arange(len(self.states))[:: max(1, cfg.frame_stride)] if cfg.frame_stride > 1 \
            else np.arange(len(self.states))
        self.sample_idx = self.sample_idx[self.reachable[self.sample_idx]]
        if not len(self.sample_idx):
            raise ValueError("No reachable action windows")
        self._pool = ThreadPoolExecutor(cfg.decode_threads) if cfg.decode_threads > 1 else None
        if verbose:
            print(f"[data] {len(self.ep_len)} episodes ({n_drop} dropped), {len(self.states)} frames, cams={self.cameras}, "
                  f"img={self.image_size}, aux_dim={self.aux.shape[1]}, chunk={K}", flush=True)

    # -- helpers
    def _select_aux(self, z, T) -> Optional[np.ndarray]:
        if self.cfg.aux_keys == () or "aux" not in z:
            if self.aux_keys:  # earlier episodes had aux -> inconsistent data
                raise ValueError("some episodes lack aux data; set DataConfig.aux_keys=() to disable aux")
            self.aux_keys = []
            return np.zeros((T, 0), np.float32)
        keys = [str(k) for k in z["aux_keys"]]
        sizes = [int(s) for s in z["aux_sizes"]] if "aux_sizes" in z and len(z["aux_sizes"]) == len(keys) else None
        aux = z["aux"].astype(np.float32)
        if sizes is None:
            sizes = [1] * len(keys) if aux.shape[1] == len(keys) else None
        if sizes is None:
            return aux
        offs = np.concatenate([[0], np.cumsum(sizes)])
        want = keys if self.cfg.aux_keys is None else [k for k in keys if any(k == w or k.startswith(w) for w in self.cfg.aux_keys)]
        if self.aux_keys is None:
            self.aux_keys = want
            o = 0
            for k in want:
                i = keys.index(k)
                self.aux_slices[k] = slice(o, o + sizes[i])
                o += sizes[i]
        elif want != self.aux_keys:
            # different priv layout across episodes: keep the intersection-compatible ordering of the first episode
            pass
        cols = []
        for k in self.aux_keys:
            if k not in keys:
                raise ValueError(f"aux key {k} missing in an episode (keys={keys})")
            i = keys.index(k)
            cols.append(aux[:, offs[i]:offs[i + 1]])
        return np.concatenate(cols, 1) if cols else np.zeros((T, 0), np.float32)

    def _peek_hw(self) -> Tuple[int, int]:
        kind, data, offs = self.ep_imgs[0][self.cameras[0]]
        img = decode_jpeg(data[offs[0]:offs[1]]) if kind == "jpg" else data[0]
        return int(img.shape[0]), int(img.shape[1])

    def __len__(self):
        return len(self.sample_idx)

    @property
    def num_frames(self):
        return len(self.states)

    def rel_targets(self, idx: np.ndarray) -> np.ndarray:
        rel = to_rel(self.actions[self.chunk_idx[idx]], self.states[idx])
        if self.cfg.chunk_target == "integrated":
            ci = self.chunk_idx[idx]
            integ = self._cd[ci] - (self._cd[idx] - self._d[idx])[:, None]   # sum_{j=t}^{t+k} d_j
            rel = np.where(ARM_MASK, integ, rel).astype(np.float32)
        return rel

    def loss_mask(self, idx: np.ndarray) -> np.ndarray:
        """bool [B,K]: True = element is a valid training target (padding handled separately)."""
        valid = self.reachable[self.chunk_idx[idx]]
        if self.cfg.exclude_padding:
            valid &= ~self.pad[idx]
        if self.cfg.chunk_target == "mask_student":
            valid &= ~self.student_win[idx]
        return valid

    def compute_normalizer(self, idx: Optional[np.ndarray] = None, max_samples: int = 200000) -> Normalizer:
        idx = self.sample_idx if idx is None else np.asarray(idx)
        if len(idx) > max_samples:
            idx = np.random.default_rng(0).choice(idx, max_samples, replace=False)
        rel = self.rel_targets(idx)
        mask = self.loss_mask(idx) if self.cfg.joint_targets != "original" or self.cfg.exclude_padding else None
        return Normalizer.compute(self.states[idx], rel, self.aux[idx] if self.aux.shape[1] else None, valid=mask)

    def split_episodes(self, val_frac: float = 0.05, seed: int = 0, min_val: int = 1) -> Tuple[np.ndarray, np.ndarray]:
        """Return (train_sample_idx, val_sample_idx) split by episode."""
        if self.cfg.recording_bank:
            if not 0 <= val_frac < 1:
                raise ValueError("Expected 0 <= val_frac < 1")
            bank = sorted(set(self.cfg.recording_bank))
            n = min(len(bank)-1, max(min_val, round(len(bank) * val_frac))) if val_frac else 0
            val_records = set(np.random.default_rng(seed).permutation(bank)[:n].tolist())
            def is_validation(meta):
                if meta["recording"] is not None:
                    return meta["recording"] in val_records
                # A stable assignment for unpaired HOME and V2 simulator seeds,
                # independent of the number/order of successful episodes.
                key = f"{seed}:{meta['task']}:sim:{meta['seed']}".encode()
                return int.from_bytes(hashlib.sha256(key).digest()[:8], "big") < val_frac * 2**64
            flags = np.array([is_validation(m) for m in self.ep_meta], dtype=bool)
            is_val = flags[self.ep_id[self.sample_idx]]
            return self.sample_idx[~is_val], self.sample_idx[is_val]
        n_ep = len(self.ep_len)
        n_val = 0 if val_frac <= 0 else max(min_val, int(round(n_ep * val_frac)))
        n_val = min(n_val, n_ep - 1)
        perm = np.random.default_rng(seed).permutation(n_ep)
        val_eps = set(perm[:n_val].tolist())
        is_val = np.array([e in val_eps for e in self.ep_id[self.sample_idx]], bool)
        return self.sample_idx[~is_val], self.sample_idx[is_val]

    def _decode_one(self, args):
        e, t, c = args
        kind, data, offs = self.ep_imgs[e][c]
        img = decode_jpeg(data[offs[t]:offs[t + 1]]) if kind == "jpg" else data[t]
        if img.shape[:2] != self.image_size:
            img = resize_image(img, self.image_size)
        return img

    def load_images(self, idx: np.ndarray) -> np.ndarray:
        """uint8 [B, V, H, W, 3]"""
        jobs = [(int(self.ep_id[i]), int(self.t[i]), c) for i in idx for c in self.cameras]
        imgs = list(self._pool.map(self._decode_one, jobs, chunksize=16)) if self._pool else [self._decode_one(j) for j in jobs]
        H, W = self.image_size
        return np.stack(imgs).reshape(len(idx), len(self.cameras), H, W, 3)

    def get_batch(self, idx: np.ndarray) -> Dict[str, torch.Tensor]:
        idx = np.asarray(idx)
        imgs = self.load_images(idx)
        return {
            "images": torch.from_numpy(imgs).permute(0, 1, 4, 2, 3).contiguous(),  # uint8 B,V,3,H,W
            "state": torch.from_numpy(self.states[idx]),
            "target": torch.from_numpy(self.rel_targets(idx)),
            "pad": torch.from_numpy(self.pad[idx]),
            "valid": torch.from_numpy(self.loss_mask(idx)),
            "real": torch.from_numpy(self.real[idx]),
            "aux": torch.from_numpy(self.aux[idx]),
            "task": torch.from_numpy(self.task[idx]),
        }

    def mixed_order(self, idx, rng):
        """Interleave independently shuffled real and sim frames without duplicating examples."""
        idx = np.asarray(idx)
        real = self.real[idx]
        if not real.any() or real.all():
            raise ValueError("Mixed training needs both real and simulated training windows")
        size = len(idx)
        # Random phase avoids preferentially placing one source in a dropped tail.
        ranks = (np.arange(size + 1) * int(real.sum()) + rng.integers(size)) // size
        slots = np.diff(ranks).astype(bool)
        order = np.empty_like(idx)
        order[slots] = rng.permutation(idx[real])
        order[~slots] = rng.permutation(idx[~real])
        return order

    def iterate(self, idx: np.ndarray, batch_size: int, shuffle: bool, rng: np.random.Generator, drop_last: bool = True,
                prefetch: int = 3):
        """Yield batches (prepared in a background thread)."""
        import queue
        import threading
        order = rng.permutation(idx) if shuffle else np.asarray(idx)
        n = len(order) // batch_size if drop_last else math.ceil(len(order) / batch_size)
        n = max(n, 1) if len(order) else 0
        q: "queue.Queue" = queue.Queue(maxsize=prefetch)
        stop = threading.Event()

        def producer():
            try:
                for b in range(n):
                    if stop.is_set():
                        return
                    q.put(self.get_batch(order[b * batch_size:(b + 1) * batch_size]))
            except Exception as ex:  # pragma: no cover
                q.put(ex)
            q.put(None)

        th = threading.Thread(target=producer, daemon=True)
        th.start()
        try:
            while True:
                item = q.get()
                if item is None:
                    break
                if isinstance(item, Exception):
                    raise item
                yield item
        finally:
            stop.set()
            while th.is_alive():
                try:
                    q.get_nowait()
                except Exception:
                    pass
                th.join(timeout=0.05)


# ----------------------------------------------------------------------------- augmentation
@dataclasses.dataclass
class AugConfig:
    shift_pad: int = 6            # random shift (DrQ-style): replicate-pad then crop back, pixels at stored res
    brightness: float = 0.25      # multiplicative U(1-b, 1+b)
    contrast: float = 0.25
    saturation: float = 0.25
    channel_mix: float = 0.06     # random 3x3 colour mixing (hue-ish), I + U(-c, c)
    noise_std: float = 0.0        # additive Gaussian pixel noise ([0,1] units); costly on CPU, real() already adds noise
    p_color: float = 0.9          # prob. a given image gets colour jitter


_LUMA = torch.tensor([0.299, 0.587, 0.114])


def augment_images(x: torch.Tensor, cfg: AugConfig, generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """x float [B,V,3,H,W] in [0,1] -> augmented independently per image (shift + one fused colour affine)."""
    B, V, C, H, W = x.shape
    N = B * V
    x = x.reshape(N, C, H, W)
    dev = x.device
    if cfg.shift_pad > 0:
        p = cfg.shift_pad
        xp = F.pad(x, (p, p, p, p), mode="replicate")
        off = torch.randint(0, 2 * p + 1, (N, 2), generator=generator).tolist()
        x = torch.stack([xp[n, :, dy:dy + H, dx:dx + W] for n, (dy, dx) in enumerate(off)])
    if cfg.p_color > 0 and (cfg.brightness or cfg.contrast or cfg.saturation or cfg.channel_mix):
        def u(scale, shape=(N,)):
            return (torch.rand(shape, generator=generator) * 2 - 1) * scale
        eye = torch.eye(3).expand(N, 3, 3)
        A = eye * (1 + u(cfg.brightness)).view(N, 1, 1)                      # brightness
        w = _LUMA.view(1, 1, 3)
        s = (1 + u(cfg.saturation)).view(N, 1, 1)
        A = (s * eye + (1 - s) * torch.ones(N, 3, 1) * w) @ A                # saturation (luma-preserving)
        if cfg.channel_mix > 0:
            A = (eye + u(cfg.channel_mix, (N, 3, 3))) @ A                    # channel mixing
        c = (1 + u(cfg.contrast)).view(N, 1, 1)                              # contrast around the gray mean
        apply = (torch.rand(N, generator=generator) < cfg.p_color).view(N, 1, 1)
        A = torch.where(apply, A, eye)
        c = torch.where(apply, c, torch.ones_like(c))
        A, c = A.to(dev), c.to(dev)
        xf = x.reshape(N, 3, H * W)
        mu = xf.mean(2, keepdim=True)                                        # N,3,1 channel means
        m = (_LUMA.to(dev).view(1, 1, 3) @ A) @ mu                           # N,1,1 gray mean after A (linear)
        # contrast folded in:  y = c*A x + (1-c) m  -> a single fused pass
        x = torch.baddbmm((1 - c) * m, c * A, xf).reshape(N, C, H, W)
    if cfg.noise_std > 0:
        x = x + torch.randn(x.shape, device=dev, generator=generator) * cfg.noise_std
    return x.clamp_(0, 1).reshape(B, V, C, H, W)
