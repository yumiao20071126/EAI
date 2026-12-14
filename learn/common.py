"""Shared helpers for the learning library (paths, sim backend, devices, image codecs)."""
from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

PROJ = Path(__file__).resolve().parents[1]          # /home/qhhu/yushi/proj
RESULTS_DIR = PROJ / "results"
TASKS: Tuple[str, ...] = ("lift", "stack", "sort")
ALL_CAMERAS: Tuple[str, ...] = ("front", "left_wrist", "right_wrist")
DEFAULT_CAMERAS: Dict[str, Tuple[str, ...]] = {
    "lift": ("front", "right_wrist"),
    "stack": ("front", "right_wrist"),
    "sort": ("front", "left_wrist", "right_wrist"),
}
# Per-arm joint order: [shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper]
GRIPPER_IDX = (5, 11)
ARM_IDX = (0, 1, 2, 3, 4, 6, 7, 8, 9, 10)
ARM_MASK = np.array([i not in GRIPPER_IDX for i in range(12)])
# condition name (CLI / perturb mode) -> canonical results-JSON condition name.
# "hard_perturb" (alias "hard") = PerturbConfig.hard(): held-out stress test, EVALUATION ONLY (never part of the
# training 'mix' distribution or of dagger's default val conditions).
CONDITIONS = {"none": "nominal", "nominal": "nominal", "real": "real_perturb", "real_perturb": "real_perturb",
              "hard": "hard_perturb", "hard_perturb": "hard_perturb"}


def setup_env_vars(num_threads: int = 1, pick_egl_device: bool = True) -> None:
    """Call at the top of worker processes (before mujoco creates a GL context).
    Also points MuJoCo's EGL renderer at the GPU with the most free memory (EGL device id == nvidia-smi index),
    unless MUJOCO_EGL_DEVICE_ID is already set."""
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    if (pick_egl_device and not os.environ.get("SLURM_JOB_ID")
            and os.environ.get("MUJOCO_GL") == "egl" and "MUJOCO_EGL_DEVICE_ID" not in os.environ):
        free = gpu_free_mb()
        if free:
            os.environ["MUJOCO_EGL_DEVICE_ID"] = str(max(free, key=lambda i: free[i]))
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[k] = str(num_threads)
    try:
        import torch
        torch.set_num_threads(num_threads)
        torch.set_num_interop_threads(1)
    except Exception:
        pass
    try:
        import cv2
        cv2.setNumThreads(1)
    except Exception:
        pass


def get_sim(backend: str = "so101sim"):
    """Return a module exposing make_env, make_expert, PerturbConfig."""
    if backend == "mock":
        from learn import mock_env
        return mock_env
    if str(PROJ) not in sys.path:
        sys.path.insert(0, str(PROJ))
    return importlib.import_module(backend)


def make_env_retry(sim, attempts: int = 6, wait_s: float = 10.0, **kw):
    """sim.make_env with retries: EGL context creation fails transiently when the shared GPUs are full."""
    last = None
    for i in range(attempts):
        try:
            return sim.make_env(**kw)
        except Exception as e:  # mujoco.FatalError: Offscreen framebuffer is not complete ...
            last = e
            print(f"[env] make_env failed ({e}); retry {i + 1}/{attempts} in {wait_s:.0f}s", flush=True)
            time.sleep(wait_s)
    raise RuntimeError(f"make_env failed after {attempts} attempts: {last}")


def perturb_name_for_seed(mode: str, seed: int) -> str:
    """mode in {none, real, mix}. 'mix' alternates by seed parity (odd -> real)."""
    mode = {"nominal": "none", "real_perturb": "real"}.get(mode, mode)
    if mode == "mix":
        return "real" if seed % 2 == 1 else "none"
    if mode not in ("none", "real"):
        raise ValueError(f"unknown perturb mode {mode}")
    return mode


def make_perturb(sim, name: str):
    """'none'|'nominal' -> PerturbConfig.none(); 'real'|'real_perturb' -> real(); 'hard'|'hard_perturb' -> hard()."""
    canon = CONDITIONS.get(name)
    if canon == "nominal":
        return sim.PerturbConfig.none()
    if canon == "real_perturb":
        return sim.PerturbConfig.real()
    if canon == "hard_perturb":
        if not hasattr(sim.PerturbConfig, "hard"):
            raise RuntimeError("condition 'hard_perturb' needs PerturbConfig.hard(), which this so101sim does not provide "
                               "yet (wait for proj/so101sim/HARD_READY)")
        return sim.PerturbConfig.hard()
    raise ValueError(f"unknown perturbation/condition name {name!r}; expected one of {sorted(CONDITIONS)}")


def obs_state(obs: Dict[str, Any]) -> np.ndarray:
    st = obs["state"]
    if "left_arm" in st:
        return np.concatenate([np.asarray(st["left_arm"], np.float32),
                               np.asarray(st["right_arm"], np.float32)]).astype(np.float32)
    if "arm" in st:  # course dual-arm dummy format (12-d under 'arm')
        a = np.asarray(st["arm"], np.float32).reshape(-1)
        if a.size == 12:
            return a
    raise KeyError(f"cannot parse state keys {list(st.keys())}")


def task_from_prompt(prompt: Optional[str], default: Optional[str] = None) -> Optional[str]:
    if prompt:
        p = prompt.lower()
        for t, kws in (("sort", ("sort",)), ("stack", ("stack",)), ("lift", ("lift", "pick"))):
            if any(k in p for k in kws):
                return t
    return default


def flatten_priv(priv: Any, prefix: str = "") -> Dict[str, np.ndarray]:
    """Flatten nested dict of numeric leaves into {key: float32 1-D array}."""
    out: Dict[str, np.ndarray] = {}
    if isinstance(priv, dict):
        for k in sorted(priv.keys()):
            out.update(flatten_priv(priv[k], f"{prefix}{k}/"))
        return out
    try:
        arr = np.asarray(priv, dtype=np.float32).reshape(-1)
    except (TypeError, ValueError):
        return out
    if arr.size == 0 or arr.size > 64:
        return out
    out[prefix.rstrip("/")] = arr
    return out


# ----------------------------------------------------------------------------- images
def resize_image(img: np.ndarray, hw: Tuple[int, int]) -> np.ndarray:
    import cv2
    if img.shape[0] == hw[0] and img.shape[1] == hw[1]:
        return img
    return cv2.resize(img, (hw[1], hw[0]), interpolation=cv2.INTER_AREA)


def encode_jpeg(img: np.ndarray, quality: int = 90) -> np.ndarray:
    import cv2
    ok, buf = cv2.imencode(".jpg", np.ascontiguousarray(img[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    assert ok
    return buf.reshape(-1)


def decode_jpeg(buf: np.ndarray) -> np.ndarray:
    import cv2
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return img[..., ::-1]


def pack_jpegs(frames: Sequence[np.ndarray], quality: int = 90) -> Tuple[np.ndarray, np.ndarray]:
    bufs = [encode_jpeg(f, quality) for f in frames]
    offs = np.zeros(len(bufs) + 1, np.int64)
    offs[1:] = np.cumsum([b.size for b in bufs])
    data = np.concatenate(bufs) if bufs else np.zeros(0, np.uint8)
    return data, offs


# ----------------------------------------------------------------------------- devices
def gpu_free_mb() -> Dict[int, int]:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        res = {}
        for line in out.strip().splitlines():
            i, f = [s.strip() for s in line.split(",")]
            res[int(i)] = int(f)
        return res
    except Exception:
        return {}


def pick_device(device: str = "auto", mem_cap_mb: int = 1100, min_free_mb: int = 1700, verbose: bool = True):
    """'cpu' | 'cuda' | 'cuda:N' | 'auto'.  GPU only if enough free memory (SPEC: others occupy ~95%).
    Caps the caching allocator so the process stays ~< 1.2 GB (allocator cap + CUDA context)."""
    import torch
    if device == "cpu" or not torch.cuda.is_available():
        return torch.device("cpu")
    free = gpu_free_mb()
    if device.startswith("cuda:"):
        idx = int(device.split(":")[1])
    else:
        if not free:
            return torch.device("cpu")
        idx = max(free, key=lambda i: free[i])
        if device == "auto" and free[idx] < min_free_mb:
            if verbose:
                print(f"[device] GPU free memory {free} MB < {min_free_mb} MB -> using CPU", flush=True)
            return torch.device("cpu")
    try:
        dev = torch.device(f"cuda:{idx}")
        total = torch.cuda.get_device_properties(idx).total_memory
        # allocator cap leaves room for the CUDA context (~300-450 MB)
        frac = max(0.005, min(1.0, (mem_cap_mb - 400) * 1024 * 1024 / total))
        torch.cuda.set_per_process_memory_fraction(frac, idx)
        torch.zeros(1, device=dev)  # init context
        if verbose:
            print(f"[device] using {dev} (free before {free.get(idx)} MB, allocator cap {frac*total/2**20:.0f} MB)", flush=True)
        return dev
    except Exception as e:  # pragma: no cover
        if verbose:
            print(f"[device] CUDA init failed ({e}); using CPU", flush=True)
        return torch.device("cpu")


# ----------------------------------------------------------------------------- misc
def write_json(path: os.PathLike, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, default=_json_default)
    os.replace(tmp, path)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    if isinstance(o, tuple):
        return list(o)
    return str(o)


def dir_size_mb(path: os.PathLike) -> float:
    tot = 0
    for root, _, files in os.walk(path):
        for f in files:
            try:
                tot += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return tot / 2**20


class Timer:
    def __init__(self):
        self.t0 = time.time()

    def __call__(self) -> float:
        return time.time() - self.t0
