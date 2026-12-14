"""Fail closed on stale, partially copied or differently configured results."""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path

from learn.common import write_json

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ("ckpt_last.pt", "ckpt_best.pt", "config.json", "log.json")


def digest(path):
    with open(path, "rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def code_id():
    """Fingerprint relevant code and calibration, including uncommitted edits."""
    h = hashlib.sha256()
    for package in ("learn", "so101sim", "cluster", "sim2real", "baseline"):
        for f in sorted((ROOT / package).glob("*.py")):
            h.update(str(f.relative_to(ROOT)).encode())
            h.update(f.read_bytes())
    for f in sorted((ROOT / "so101sim/assets").rglob("*")):
        if not f.name.startswith(".") and f.suffix in (".stl", ".npz"):
            h.update(str(f.relative_to(ROOT)).encode())
            h.update(digest(f).encode())
    for f in sorted((ROOT / "track1_reference_scripts/calibration/robot_joints").glob("eai-robot-bi-follower_*.json")):
        h.update(f.read_bytes())
    for f in (os.environ.get("TRACK1_IK_CONFIG") or ROOT / "sim2real/calibration.json",
              os.environ.get("SO101_URDF") or ROOT / "track1_reference_scripts/assets/SO101/so101.urdf"):
        h.update(Path(f).read_bytes())
    return h.hexdigest()


def guard(directory, description):
    """Reserve one directory for one recipe. Never adopt unversioned outputs."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "recipe.json"
    key = json.loads(json.dumps(description, default=str, allow_nan=False))
    if path.is_file():
        if json.loads(path.read_text()) != key:
            raise ValueError(f"Recipe changed in {directory}; use a fresh run directory")
    elif any(directory.iterdir()):
        raise ValueError(f"No provenance in nonempty {directory}; use a fresh run directory")
    else:
        write_json(path, key)
    return digest(path)


def collection_key(cfg):
    return dict(config=asdict(cfg), code=code_id(),
                reset_bank_sha256=digest(cfg.reset_bank) if cfg.reset_bank else None,
                student_sha256=digest(cfg.student_ckpt) if cfg.student_ckpt else None)


def training_key(cfg):
    # Include contents, not just folder paths: identical paths can contain
    # regenerated or repaired episodes, or a different parent checkpoint.
    h = hashlib.sha256()
    for directory in cfg.data_dirs:
        files = sorted(Path(directory).glob("ep_*.npz"))
        if not files:
            raise FileNotFoundError(f"No training episodes in {directory}")
        for f in files:
            h.update(str(f).encode())
            h.update(digest(f).encode())
    return dict(config=asdict(cfg), code=code_id(), episodes_sha256=h.hexdigest(),
                init_sha256=digest(cfg.init_ckpt) if cfg.init_ckpt else None)


def cached_training(cfg):
    folder = Path(cfg.out_dir)
    key = guard(folder, training_key(cfg))
    done = folder / "completed.json"
    if not done.exists():
        return None
    record = json.loads(done.read_text())
    if (record["recipe"] != key or set(record["files"]) != set(ARTIFACTS)
            or any(not (folder / f).is_file() or digest(folder / f) != sha
                   for f, sha in record["files"].items())):
        raise ValueError(f"Checkpoint or training record mismatch in {folder}")
    return record["result"]


def finish_training(cfg, result):
    folder = Path(cfg.out_dir)
    if result["steps"] < 1 or (cfg.require_cuda and not result["meta"]["device"].startswith("cuda")):
        raise RuntimeError("Training did not finish on the requested device")
    if json.loads((folder / "config.json").read_text())["train"] != json.loads(json.dumps(asdict(cfg))):
        raise ValueError("Training configuration changed during this run")
    files = {name: digest(folder / name) for name in ARTIFACTS}
    write_json(folder / "completed.json", dict(recipe=digest(folder / "recipe.json"), files=files, result=result))
