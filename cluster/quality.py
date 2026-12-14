"""Validate the actual simulator files, including every saved image, before training."""
from collections import Counter
import json
from pathlib import Path

import numpy as np

from cluster.real_profile import training_id
from learn.common import DEFAULT_CAMERAS, decode_jpeg
from learn.joint_space import STEP, corrected_episode, reachable_targets, rollout_labels


def audit(cfg):
    observed, kept, layouts, latency = (Counter() for _ in range(4))
    frames = masked = repeated = failed = contacts = 0
    accepted, friction, mass = [], [], []
    seeds = range(cfg.seed_start, cfg.seed_start + cfg.num_episodes)
    folder = Path(cfg.out_dir)
    if {f.name for f in folder.glob("ep_*.npz")} != {f"ep_{seed:06d}.npz" for seed in seeds}:
        raise ValueError(f"Missing or unexpected seeds in {folder}")
    for seed in seeds:
        path = folder / f"ep_{seed:06d}.npz"
        with np.load(path, allow_pickle=False) as data:
            if (str(data["task"]) != cfg.task or int(data["seed"]) != seed
                    or str(data["actor"]) != cfg.actor or tuple(data["cameras"]) != DEFAULT_CAMERAS[cfg.task]):
                raise ValueError(f"Wrong episode identity or camera order: {path}")
            n = int(data["steps"])
            if n < 1 or any(data[k].shape != (n, 12) or not np.isfinite(data[k]).all()
                            for k in ("state", "action", "expert_action")):
                raise ValueError(f"Invalid state or targets: {path}")
            for cam in DEFAULT_CAMERAS[cfg.task]:
                buf, offsets = data["jpg_" + cam], data["jpg_" + cam + "_off"]
                if (len(offsets) != n+1 or offsets[0] or offsets[-1] != len(buf)
                        or not np.all(np.diff(offsets) > 0)):
                    raise ValueError(f"Broken frame offsets in {path}, {cam}")
                for start, end in zip(offsets, offsets[1:]):
                    frame = buf[start:end]
                    if frame[-2:].tobytes() != b"\xff\xd9":
                        raise ValueError(f"Truncated JPEG in {path}, {cam}")
                    image = decode_jpeg(frame)
                    if image.shape != (*cfg.image_size, 3) or np.ptp(image) == 0:
                        raise ValueError(f"Invalid image in {path}, {cam}")
            meta = json.loads(str(data["domain_json"]))
            source = meta["source"]
            if source == "recorded" and not training_id(cfg.task, meta["episode"]):
                raise ValueError(f"Holdout leakage in {path}")
            observed[source] += 1
            collision, success = bool(data["arm_contact"]), bool(data["success"])
            contacts += int(collision)
            failed += int(not success)
            if cfg.actor in ("expert", "dart") and (not success or collision):
                continue
            if cfg.actor in ("mixture", "student"):
                q, u = rollout_labels(data["state"], data["expert_action"], data["action"], cfg.task)
                src = data["src"]
                if src.shape != (n,) or not np.isin(src, (0, 1)).all():
                    raise ValueError(f"Invalid DAgger action sources in {path}")
                sl = slice(None) if cfg.task == "sort" else slice(6, None)
                if not cfg.noise_in_mixture and not np.allclose(
                        u[src == 0, sl], data["action"][src == 0, sl], atol=1e-6, rtol=0):
                    raise ValueError(f"Recorded teacher override differs from supervision in {path}")
            else:
                q, u = corrected_episode(data["state"], data["expert_action"], cfg.task, use_motion=False)
                if np.any(np.abs(np.diff(u, axis=0)) > STEP + 1e-6):
                    raise ValueError(f"Discontinuous supervision in {path}")
            frames += n
            masked += int((~reachable_targets(q, u)).sum())
            kept[source] += 1
            layouts[meta["layout"]] += 1
            latency[meta["latency_steps"]] += 1
            repeated += meta["repeated_frames"]
            friction.append(meta["right_pad_mu"])
            mass.append(1000 * meta["red_kg"])
            accepted.append(seed)
    if not accepted or frames == masked:
        raise ValueError(f"No usable demonstrations for {cfg.task}")
    if cfg.num_episodes >= 30 and (set(kept) != {"home", "recorded", "v2"} or len(layouts) != 4):
        raise ValueError(f"Missing demonstration coverage after filtering: {kept}, {layouts}")
    return dict(sources=dict(observed), kept=dict(kept), layouts=dict(layouts), latency=dict(latency),
                frames=frames, masked=masked, repeated_frames=repeated, failed=failed, contacts=contacts,
                accepted=accepted, right_friction=[min(friction), max(friction)], red_grams=[min(mass), max(mass)])
