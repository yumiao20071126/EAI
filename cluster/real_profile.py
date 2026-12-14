"""Fit a simulation reset bank from the *training split only* of the course recordings."""
import argparse
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import pyarrow.parquet as pq

from baseline.perception import Camera, detect_cubes
from cluster.prepare_real import EXCLUDE, to_sim
from learn.common import DEFAULT_CAMERAS, write_json
from learn.provenance import digest
from sim2real.audit_demos import first_frames
from sim2real.board import register_board
from sim2real.calibration import load_profile
from so101sim import layout as L

VERSION = "real-start-v1"


def training_id(task, eid):
    return eid >= 0 and eid % 5 != 0 and eid not in EXCLUDE.get(task, {})


def joint_rows(archive, task):
    prefix = f"eai/{task}/"
    info = json.loads(archive.read(prefix + "meta/info.json"))
    if info["fps"] != 30:
        raise ValueError("Expected the 30 Hz course recordings")
    profile = load_profile()
    rows = {}
    for path in sorted(archive.namelist()):
        if not path.startswith(prefix + "data/") or not path.endswith(".parquet"):
            continue
        tab = pq.ParquetFile(BytesIO(archive.read(path))).read(
            columns=["episode_index", "frame_index", "observation.state"]).to_pydict()
        for i in np.flatnonzero(np.asarray(tab["frame_index"]) == 0):
            eid = int(tab["episode_index"][i])
            if not training_id(task, eid):
                continue
            if eid in rows:
                raise ValueError(f"Duplicate first frame {task}/{eid}")
            values = tab["observation.state"][i]
            if len(values) != (12 if task == "sort" else 6):
                raise ValueError(f"Wrong arm count for {task}/{eid}")
            rows[eid] = dict(episode=eid, q=to_sim([values], profile)[0].tolist())
    expected = {i for i in range(info["total_episodes"]) if training_id(task, i)}
    if not rows or rows.keys() != expected:
        raise ValueError(f"Incomplete first-frame coverage for {task}")
    return rows


def build(archive, task):
    rows = joint_rows(archive, task)
    nominal = load_profile().scene
    camera = Camera(nominal.front_K, nominal.front_dist, nominal.front_T, *nominal.front_wh)
    colors = ("red",) if task == "lift" else ("red", "green")
    box = "middle" if task == "sort" else "right"
    x0, x1, y0, y1 = L.BOXES[box]
    for eid, image in first_frames(archive, f"eai/{task}/"):
        if eid not in rows:
            continue
        try:
            reg = register_board(image, camera)
        except ValueError:
            continue  # A bad tape fit must not discard a good measured joint vector.
        row = rows[eid]
        row["front"] = [*reg.camera.C.tolist(), reg.yaw_deg]
        objects = detect_cubes(image, reg.camera, colors, xy_bounds=((x0, x1), (y0, y1)))
        if all(objects[c] is not None for c in colors):
            row["cubes"] = [[*objects[c].xy.tolist(), objects[c].yaw] for c in colors]
            # Small patches on the top faces avoid shading on vertical faces.
            # Reject implausible colours rather than painting occluders into the model.
            rgb = {}
            for color, obj in objects.items():
                center = reg.camera.project([[*obj.xy, .03]])[0].reshape(2)
                u, v = np.rint(center).astype(int)
                if 6 <= u < image.shape[1]-6 and 6 <= v < image.shape[0]-6:
                    patch = np.median(image[v-5:v+6, u-5:u+6], axis=(0, 1))
                    k = 0 if color == "red" else 1
                    if patch[k] > max(np.delete(patch, k)) + 30:
                        rgb[color] = patch.tolist()
            # Median across the central board strip suppresses cubes and dark tape.
            table = np.median(image[190:345, 160:495], axis=(0, 1))
            if 110 < table.min() and table.max() < 246 and np.ptp(table) < 40:
                rgb["table"] = table.tolist()
            row["rgb"] = rgb
    records = [rows[k] for k in sorted(rows)]
    if sum("cubes" in row for row in records) < len(records) / 2:
        raise ValueError(f"Insufficient calibrated cube detections for {task}")
    return dict(schema=VERSION, task=task, records=records)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--tasks", nargs="+", choices=tuple(DEFAULT_CAMERAS), default=list(DEFAULT_CAMERAS))
    args = p.parse_args()
    cv2.setNumThreads(1)
    sha = digest(args.dataset)
    with ZipFile(args.dataset) as archive:
        for task in args.tasks:
            bank = build(archive, task)
            bank["dataset_sha256"] = sha
            rows = bank["records"]
            write_json(args.out / f"{task}.json", bank)
            print(task, "poses", len(rows), "layouts", sum("cubes" in r for r in rows),
                  "median camera [x,y,z,yaw]", np.round(np.median(
                      [r["front"] for r in rows if "front" in r], axis=0), 4), flush=True)


if __name__ == "__main__":
    main()
