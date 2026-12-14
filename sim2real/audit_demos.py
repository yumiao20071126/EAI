"""Check camera registration and estimate *initial* offsets from course demonstrations.

Only reads dataset.zip. No device access, no policy training or automatic changes to
the deployment profile. A nominal cube location at contact is a proxy, not ground truth.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import av
import cv2
import numpy as np
import pyarrow.parquet as pq
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from baseline.calib import calibration_from_layout
from baseline.kinematics import ARM_JOINTS
from baseline.policy import VisualIKPolicy
from so101sim.layout import in_box
from .board import register_board


ROOT = Path(__file__).resolve().parents[1]
VIDEO = "videos/observation.images.front/"


def first_frames(archive, root):
    info = json.loads(archive.read(root + "meta/info.json"))
    videos = defaultdict(dict)
    for name in sorted(archive.namelist()):
        if name.startswith(root + "meta/episodes/") and name.endswith(".parquet"):
            columns = ["episode_index", VIDEO + "chunk_index", VIDEO + "file_index", VIDEO + "from_timestamp"]
            for row in pq.read_table(BytesIO(archive.read(name)), columns=columns).to_pylist():
                path = root + VIDEO + "chunk-%03d/file-%03d.mp4" % (
                    row[VIDEO + "chunk_index"], row[VIDEO + "file_index"])
                frame = round(info["fps"] * row[VIDEO + "from_timestamp"])
                videos[path][frame] = row["episode_index"]
    for name, indices in videos.items():
        with av.open(BytesIO(archive.read(name))) as stream:
            video = stream.streams.video[0]
            last = max(indices)
            for frame in stream.decode(video):
                index = round(frame.pts * frame.time_base * info["fps"])
                if index in indices:
                    yield indices[index], frame.to_ndarray(format="rgb24")
                if index >= last:
                    break


def camera_check(z, task, root):
    policy = VisualIKPolicy(task, calibration_from_layout())
    colors = ("red",) if task == "lift" else ("red", "green")
    box = "middle" if task == "sort" else "right"
    nominal = policy.front
    valid, detected, results, failed = [0, 0], [0, 0], {}, []
    for episode, image in first_frames(z, root):
        results[episode] = {}
        policy.obs = {"images": {"front": image}}
        for i in (0, 1):
            try:
                policy.front = register_board(image, nominal).camera if i else nominal
            except ValueError:
                failed.append(episode)
                continue
            est = policy._front_detect(colors)
            detected[i] += int(all(est.values()))
            valid[i] += int(all(e is not None and in_box(e.xy, box) for e in est.values()))
            if i:
                results[episode] = {c: obj.xy for c, obj in est.items() if obj is not None}
    if len(results) != json.loads(z.read(root + "meta/info.json"))["total_episodes"]:
        raise ValueError("Incomplete first-frame coverage")
    print(json.dumps(dict(task=task, episodes=len(results), detected_before_after=detected,
                          in_box_before_after=valid, registration_miss=failed)), flush=True)
    return results


def demo_scale(arm):
    # The supplied follower state is quantized as RANGE_M100_100 for the five
    # revolute joints. Do not apply this scale to live degree-mode observations.
    folder = ROOT / "track1_reference_scripts/calibration/robot_joints"
    motors = json.loads((folder / f"eai-robot-bi-follower_{arm}.json").read_text())
    span = np.array([motors[m]["range_max"] - motors[m]["range_min"] for m in ARM_JOINTS])
    return span * (360. / (4095 * 200))


def contacts(z, root, detections, arm):
    cols = slice(0, 6) if arm == "left" else slice(-6, None)
    cube, held = ("green", 28.) if arm == "left" else ("red", 31.4)
    scale = demo_scale(arm)
    for name in sorted(z.namelist()):
        if not name.startswith(root + "data/") or not name.endswith(".parquet"):
            continue
        data = pq.read_table(BytesIO(z.read(name)), columns=["observation.state", "action", "episode_index"])
        q = np.array(data["observation.state"].to_pylist())[:, cols]
        a = np.array(data["action"].to_pylist())[:, cols]
        ids = data["episode_index"].to_numpy()
        # Verify the follower scale against the raw integer tick grid.
        ticks = q[:, :5] * scale * (4095 / 360.)
        if np.max(np.abs(2 * ticks - np.rint(2 * ticks))) > 0.001:
            raise ValueError(f"Unexpected position units or calibration in {name}")
        for eid in np.unique(ids):
            if cube not in detections[eid]:
                continue
            state, command = q[ids == eid], a[ids == eid]
            jaw = state[:, 5]
            # First sustained closing event following an open hand.
            onset = np.flatnonzero((np.maximum.accumulate(jaw) > held + 3) & (jaw > held - 2.5)
                                   & (jaw < held + 1.3) & (command[:, 5] < held - 3))
            if not len(onset):
                continue
            j = onset[0]
            if j + 4 >= len(jaw) or abs(jaw[j + 4] - held) > 2:
                continue
            yield (eid, state[j:j + 3, :5].mean(0) * scale, [*detections[eid][cube], 0.015], jaw[j + 4])


def fit(arm, samples):
    solver = VisualIKPolicy("sort", calibration_from_layout()).ik[arm]
    eid, degrees, points, grip = map(np.array, zip(*samples))
    train = (eid % 5) != 0
    if train.sum() < 20 or (~train).sum() < 5:
        raise ValueError("Insufficient contacts to estimate offsets")

    def errors(offset):
        T = solver.T_base
        for A, q in zip(solver.A, np.deg2rad(degrees + offset).T):
            T = np.broadcast_to(T @ A, (len(q), 4, 4)).copy()
            T[:, :3, :3] = T[:, :3, :3] @ Rotation.from_euler("z", q[:, None]).as_matrix()
        # Local centre of a held cube, from baseline grasp geometry.
        return 1000 * (T[:, :3, 3] + T[:, :3, :3] @ np.array([0.006, 0., -0.096]) - points)

    def loss(offset):
        return np.r_[errors(offset)[train].ravel(), offset * [2, 2, 2, 2, 4]]

    bounds = np.array([10., 10., 10., 10., 7.])
    fit = least_squares(loss, np.zeros(5), bounds=(-bounds, bounds), loss="soft_l1", f_scale=5)
    if not fit.success:
        raise RuntimeError(fit.message)
    medians = [round(float(np.median(np.linalg.norm(errors(x)[~train], axis=1))), 2)
               for x in (np.zeros(5), fit.x)]
    print(json.dumps(dict(arm=arm, train=int(train.sum()), held_out=int((~train).sum()),
                          held_pct=round(float(np.median(grip[train])), 2),
                          estimated_offset_deg=fit.x.round(2).tolist(), median_proxy_mm_before_after=medians)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    samples = defaultdict(list)
    with ZipFile(args.dataset) as archive:
        for task in ("lift", "stack", "sort"):
            root = f"eai/{task}/"
            det = camera_check(archive, task, root)
            for arm in (("left", "right") if task == "sort" else ("right",)):
                samples[arm].extend(contacts(archive, root, det, arm))
    for arm, data in samples.items():
        fit(arm, data)


if __name__ == "__main__":
    main()
