"""Convert course LeRobot recordings to 20 Hz episode files without cross-episode chunks."""
import argparse
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import av
import cv2
import numpy as np
import pyarrow.parquet as pq

from learn.common import DEFAULT_CAMERAS, pack_jpegs, write_json
from learn.provenance import code_id, digest, guard
from sim2real.audit_demos import demo_scale
from sim2real.calibration import JAW_RAD, PARK_RAD, load_profile

SIZE = (144, 192)
EXCLUDE = {"sort": {4: "hand in frame", 18: "red not sorted", 29: "incomplete 23-frame episode"}}


def sample_indices(length):
    """Nearest recorded 30 Hz frame for each 20 Hz tick within one episode."""
    samples = np.floor(np.arange(0, length, 1.5) + .5).astype(int)
    return samples[samples < length]


def to_sim(array, profile):
    # The leader's recorded targets are commands in the follower's normalized
    # action space. Convert both through the follower profile, never as degrees.
    array = np.asarray(array, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] not in (6, 12) or not np.isfinite(array).all():
        raise ValueError("Invalid joint series")
    out = np.tile(np.r_[PARK_RAD, 0.], (len(array), 2))
    for side, start in (("left", 0), ("right", 6)):
        if side == "left" and array.shape[1] == 6:
            continue
        arm = profile.arms[side]
        raw = array[:, -6:] if side == "right" else array[:, :6]
        out[:, start:start+5] = np.deg2rad(raw[:, :5] * demo_scale(side) + arm.offset)
        out[:, start+5] = np.interp(raw[:, 5], arm.gripper, JAW_RAD)
    return out.astype(np.float32)


def decode(z, video, indices, flip):
    frames = {}
    with av.open(BytesIO(z.read(video))) as container:
        stream = container.streams.video[0]
        context = getattr(stream, "cctx", stream)
        context.thread_count = 3
        context.thread_type = "AUTO"
        for frame in container.decode(stream):
            idx = round(frame.pts * frame.time_base * 30)
            if idx in indices:
                rgb = frame.to_ndarray(format="rgb24")
                if flip:
                    rgb = rgb[::-1, ::-1]
                frames[idx] = cv2.resize(rgb, SIZE[::-1], interpolation=cv2.INTER_AREA)
                if len(frames) == len(indices):
                    break
    if frames.keys() != indices:
        raise ValueError(f"Missing frames in {video}")
    return frames


def convert(dataset, task, directory, limit=None):
    cv2.setNumThreads(1)
    directory = Path(directory)
    guard(directory, dict(dataset=digest(dataset), code=code_id(), task=task, limit=limit))
    profile = load_profile()
    prefix = f"eai/{task}/"
    cameras = DEFAULT_CAMERAS[task]
    counts = {"train": 0, "heldout": 0}
    with ZipFile(dataset) as z:
        info = json.loads(z.read(prefix + "meta/info.json"))
        if info["fps"] != 30:
            raise ValueError("Expected the 30 Hz course recordings")
        parts = sorted(f for f in z.namelist() if f.startswith(prefix + "meta/episodes/") and f.endswith(".parquet"))
        for part in parts:
            episodes = pq.ParquetFile(BytesIO(z.read(part))).read().to_pylist()
            episodes = [e for e in episodes if e["episode_index"] not in EXCLUDE.get(task, {})
                        and (limit is None or e["episode_index"] < limit)]
            if not episodes:
                continue
            samples, data = {}, {}
            for e in episodes:
                eid = e["episode_index"]
                # Nearest recorded frame for every 50 ms control tick, within this episode.
                samples[eid] = sample_indices(e["length"])
                file = prefix + "data/chunk-%03d/file-%03d.parquet" % (e["data/chunk_index"], e["data/file_index"])
                if file not in data:
                    cols = ["episode_index", "frame_index", "observation.state", "action"]
                    table = pq.ParquetFile(BytesIO(z.read(file))).read(columns=cols)
                    data[file] = {k: np.asarray(table[k].to_pylist()) for k in cols}
                tab = data[file]
                rows = np.flatnonzero(tab["episode_index"] == eid)
                if not np.array_equal(tab["frame_index"][rows], np.arange(e["length"])):
                    raise ValueError(f"Frame mismatch in {file}, episode {eid}")
                ix = rows[samples[eid]]
                state = to_sim(tab["observation.state"][ix], profile)
                action = to_sim(tab["action"][ix], profile)
                e["payload"] = dict(state=state, expert_action=action, action=action, seed=eid, actor="real",
                                    steps=len(ix), success=True, task=task, cameras=np.array(cameras))
            for cam in cameras:
                key = "wrist" if task != "sort" and cam == "right_wrist" else cam
                base = "videos/observation.images." + key + "/"
                videos = {}
                for e in episodes:
                    file = prefix + base + "chunk-%03d/file-%03d.mp4" % (e[base+"chunk_index"], e[base+"file_index"])
                    idx = round(e[base+"from_timestamp"] * 30) + samples[e["episode_index"]]
                    videos.setdefault(file, []).append((e, idx))
                for video, group in videos.items():
                    flip = cam != "front" and profile.arms[cam.split("_")[0]].rotate_wrist_180
                    frames = decode(z, video, {int(i) for _, ids in group for i in ids}, flip)
                    for e, ids in group:
                        buf, offsets = pack_jpegs([frames[i] for i in ids], quality=90)
                        e["payload"]["jpg_" + cam] = buf
                        e["payload"]["jpg_" + cam + "_off"] = offsets
                    del frames
            for e in episodes:
                eid = e["episode_index"]
                split = "heldout" if eid % 5 == 0 else "train"
                folder = directory / split
                folder.mkdir(parents=True, exist_ok=True)
                dest = folder / f"ep_{eid:06d}.npz"
                tmp = dest.with_suffix(".tmp.npz")
                np.savez(tmp, **e["payload"])
                tmp.replace(dest)
                counts[split] += 1
            print(task, part, counts, flush=True)
        if limit is None and sum(counts.values()) + len(EXCLUDE.get(task, {})) != info["total_episodes"]:
            raise RuntimeError("Unexpected episode count")
    write_json(directory / "manifest.json", dict(task=task, counts=counts, excluded=EXCLUDE.get(task, {}),
               image_size=SIZE, fps=20, label="recorded follower command", heldout="episode_index % 5 == 0"))
    return counts


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("task", choices=tuple(DEFAULT_CAMERAS))
    ap.add_argument("out", type=Path)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    convert(args.dataset, args.task, args.out, args.limit)
