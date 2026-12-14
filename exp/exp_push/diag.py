"""Failure-mode diagnosis for a learned checkpoint on VALIDATION seeds (exp_push).

Rolls out the student exactly like learn.evaluate (whole returned action sequence executed), records the
privileged state trace (for classification only) and the reactive expert's phase at every visited state, then
classifies each episode. Optionally writes contact sheets (front over wrist, every `--sheet-every` steps).

python exp/exp_push/diag.py --ckpt ... --task stack --condition real_perturb --seed-start 50000 --num-episodes 100 \
    --workers 4 --out exp/exp_push/diag/xxx.json --sheets 6
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/qhhu/yushi/proj")

_W = {}


def _init(args):
    from learn.common import setup_env_vars
    setup_env_vars(1)
    _W["args"] = args


def _setup():
    a = _W["args"]
    if "env" in _W:
        return
    from learn.common import get_sim, make_env_retry, make_perturb
    from learn.policy import LearnedPolicy
    from learn.train import load_checkpoint
    mc = load_checkpoint(a["ckpt"])["model_cfg"]
    sim = get_sim("so101sim")
    _W["env"] = make_env_retry(sim, task=a["task"], image_size=tuple(mc["image_size"]),
                               cameras=tuple(mc["cameras"]) if a["task"] != "sort" else ("front", "left_wrist", "right_wrist"),
                               perturb=make_perturb(sim, a["condition"]), max_steps=None)
    _W["pol"] = LearnedPolicy(a["ckpt"], device="cpu", n_exec=a["n_exec"], num_threads=1, task=a["task"])
    _W["ex"] = sim.make_expert(a["task"])
    _W["cams"] = tuple(mc["cameras"])


def _xy(p):
    return np.asarray(p[:2], float)


def classify_stack(tr, success, init):
    if success:
        return "success"
    g = np.array([t["grasp_red"] for t in tr])
    if not g.any():
        return "never_grasped"
    last = tr[-1]
    gmove = np.linalg.norm(_xy(last["green_pos"]) - _xy(init["green_pos"]))
    off = np.linalg.norm(_xy(last["red_pos"]) - _xy(last["green_pos"]))
    red_on_green = last["cubes_touch"] and last["red_pos"][2] > last["green_pos"][2] + 0.02
    if not last["green_table"] or gmove > 0.03:
        return "green_knocked"
    if last["grasp_red"]:
        return "still_holding_red"
    if red_on_green and off >= 0.015:
        return "on_green_offset"
    if red_on_green and last["touch_red"]:
        return "on_green_robot_touching"
    if red_on_green:
        return "on_green_not_stable"
    if last["red_bottom_z"] < 0.006:
        return "red_on_table"
    return "other"


def classify_lift(tr, success, init):
    if success:
        return "success"
    g = np.array([t["grasp_red"] for t in tr])
    if not g.any():
        return "never_grasped"
    last = tr[-1]
    if last["grasp_red"]:
        return "holding_not_high"
    return "dropped_or_released"


def classify_sort(tr, success, init):
    if success:
        return "success"
    from so101sim import layout as L
    last = tr[-1]
    r_ok = L.in_box(np.asarray(last["red_pos"]), "right")
    g_ok = L.in_box(np.asarray(last["green_pos"]), "left")
    gr = np.array([t["grasp_red"] for t in tr]).any()
    gg = np.array([t["lgrasp_green"] for t in tr]).any()
    return f"red_{'inbox' if r_ok else ('grasped' if gr else 'nograsp')}__green_{'inbox' if g_ok else ('grasped' if gg else 'nograsp')}"


def run(seed):
    import cv2  # noqa
    _setup()
    a = _W["args"]
    env, pol, ex = _W["env"], _W["pol"], _W["ex"]
    t0 = time.time()
    obs, info = env.reset(seed=seed)
    pol.reset()
    ex.reset(env)
    pv = info["priv"]
    init = {"red_pos": np.asarray(pv["red_pos"]).tolist(), "green_pos": np.asarray(pv["green_pos"]).tolist()}
    tr, frames = [], []
    steps, success, done = 0, False, False
    want_frames = a["sheets"] > 0
    while not done:
        seq = np.asarray(pol.get_action(obs), np.float32).reshape(-1, 12)
        for act in seq:
            ex.act(env)
            ph = dict(ex.phase) if isinstance(ex.phase, dict) else {"right": str(ex.phase)}
            tr.append({"t": steps, "phase_r": ph.get("right"), "phase_l": ph.get("left"),
                       "grasp_red": bool(pv["right_grasp_red"]), "touch_red": bool(pv["right_touch_red"]),
                       "lgrasp_green": bool(pv["left_grasp_green"]),
                       "cubes_touch": bool(pv["cubes_touch"]), "red_pos": np.round(np.asarray(pv["red_pos"]), 4).tolist(),
                       "green_pos": np.round(np.asarray(pv["green_pos"]), 4).tolist(),
                       "red_bottom_z": float(pv["red_bottom_z"]), "green_table": bool(pv["green_table_contact"]),
                       "ee": np.round(np.asarray(pv["right_ee_pos"]), 4).tolist(), "grip_cmd": float(act[11])})
            if want_frames and steps % a["sheet_every"] == 0:
                frames.append(np.concatenate([obs["images"][c] for c in _W["cams"]], 0))
            obs, _, term, trunc, info = env.step(act)
            pv = info["priv"]
            steps += 1
            success = success or bool(info.get("success", False))
            done = bool(term or trunc)
            if done:
                break
    cls = {"stack": classify_stack, "lift": classify_lift, "sort": classify_sort}[a["task"]](tr, success, init)
    last_phases = Counter(t["phase_r"] for t in tr[-60:]).most_common(3)
    grasp = np.array([t["grasp_red"] for t in tr])
    onsets = int(np.sum(grasp[1:] & ~grasp[:-1]) + grasp[0])
    first_grasp = int(np.argmax(grasp)) if grasp.any() else -1
    last = tr[-1]
    res = {"seed": seed, "success": success, "steps": steps, "class": cls, "last_phases": last_phases,
           "grasp_onsets": onsets, "first_grasp_t": first_grasp,
           "final_offset_cm": round(100 * float(np.linalg.norm(_xy(last["red_pos"]) - _xy(last["green_pos"]))), 2),
           "green_moved_cm": round(100 * float(np.linalg.norm(_xy(last["green_pos"]) - _xy(init["green_pos"]))), 2),
           "red_bottom_z_cm": round(100 * last["red_bottom_z"], 2), "time": time.time() - t0}
    if want_frames and not success and frames:
        res["frames_path"] = None
        out = Path(a["sheet_dir"])
        out.mkdir(parents=True, exist_ok=True)
        tiles = frames[:40]
        per_row = 10
        rows = []
        for i in range(0, len(tiles), per_row):
            row = tiles[i:i + per_row]
            while len(row) < per_row:
                row.append(np.zeros_like(tiles[0]))
            rows.append(np.concatenate(row, 1))
        sheet = np.concatenate(rows, 0)
        p = out / f"{a['task']}_{a['condition']}_{seed}_{cls}.png"
        import cv2
        cv2.imwrite(str(p), sheet[..., ::-1])
        res["frames_path"] = str(p)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--condition", default="nominal")
    ap.add_argument("--seed-start", type=int, default=50000)
    ap.add_argument("--num-episodes", type=int, default=50)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-exec", type=int, default=None)
    ap.add_argument("--sheets", type=int, default=0, help="write contact sheets for failures (0=off)")
    ap.add_argument("--sheet-every", type=int, default=10)
    ap.add_argument("--sheet-dir", default="/home/qhhu/yushi/proj/exp/exp_push/diag/sheets")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    seeds = list(range(args.seed_start, args.seed_start + args.num_episodes))
    assert all(50000 <= s < 50200 for s in seeds), "diagnosis only on validation seeds"
    a = vars(args)
    t0 = time.time()
    with mp.get_context("spawn").Pool(min(args.workers, 6), initializer=_init, initargs=(a,)) as pool:
        res = list(pool.imap_unordered(run, seeds))
    res.sort(key=lambda r: r["seed"])
    n = len(res)
    succ = [r for r in res if r["success"]]
    summ = {"ckpt": args.ckpt, "task": args.task, "condition": args.condition, "seeds": [seeds[0], seeds[-1]],
            "n_exec": args.n_exec, "episodes": n, "successes": len(succ),
            "avg_steps_success": float(np.mean([r["steps"] for r in succ])) if succ else None,
            "classes": dict(Counter(r["class"] for r in res).most_common()), "wall_s": time.time() - t0}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump({"summary": summ, "episodes": res}, open(args.out, "w"), indent=1, default=str)
    print(json.dumps(summ, indent=1, default=str))
    for r in res:
        if not r["success"]:
            print(r["seed"], r["class"], "steps", r["steps"], "onsets", r["grasp_onsets"], "first_grasp", r["first_grasp_t"],
                  "off_cm", r["final_offset_cm"], "green_moved", r["green_moved_cm"], "red_z", r["red_bottom_z_cm"],
                  "last_phases", r["last_phases"])


if __name__ == "__main__":
    main()
