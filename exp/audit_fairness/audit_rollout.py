"""Fairness audit rollouts (auditor's own tool; analysis only, never used for training/selection).

Runs any of {student checkpoint, rule_based, rule_based_front, teacher} with exactly the episode semantics of
learn.evaluate / baseline/eval_baseline.py (obs -> get_action -> execute every returned action -> stop on
terminated/truncated). The POLICY only ever receives `obs`. Everything below marked EVALUATOR-SIDE reads the true sim
state after each step, purely for measurement:
  * arm-arm clearance (robot-robot contacts are disabled in the sim): min signed distance between all left-arm and
    right-arm geoms (link meshes = convex hulls of their vertices + primitive pad/palm/housing/wrist boxes) = "hull",
    and between the primitive boxes only = "box" (lies inside the real gripper -> negative = certain collision)
  * physics-exploit signals: cube speeds, per-step cube displacement, free flight (cube above the table and touched
    by no robot geom), min cube bottom height, contact penetration depths, release height of each cube.

Writes exp/audit_fairness/out/<tag>.json (NOT proj/results/: the report builder must never ingest audit re-runs).

  python exp/audit_fairness/audit_rollout.py --method student --ckpt exp/exp_sort/cont/ckpt/iter7/ckpt_last.pt \
      --task sort --condition nominal --seeds 100000:100030 --workers 6 --tag sort_bcd_nominal
  python exp/audit_fairness/audit_rollout.py --method rule_based --task sort ...
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

PROJ = Path("/home/qhhu/yushi/proj")
OUT = PROJ / "exp" / "audit_fairness" / "out"
DISTMAX = 0.05
BASELINE_METHODS = {"rule_based": {}, "rule_based_front": {"use_wrist": False, "wrist_place_refine": False}}


class ArmClearance:
    def __init__(self, model):
        import mujoco
        self.mj, self.m = mujoco, model
        self.d = mujoco.MjData(model)
        bn = lambda g: mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[g]) or ""
        L = [g for g in range(model.ngeom) if bn(g).startswith("left/")]
        R = [g for g in range(model.ngeom) if bn(g).startswith("right/")]
        self.pairs = np.array([(a, b) for a in L for b in R], np.int64)
        prim = lambda g: model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH
        self.prim = np.array([prim(a) and prim(b) for a, b in self.pairs], bool)
        self.rb = model.geom_rbound.copy()
        self.bn = bn

    def __call__(self, qpos):
        mj = self.mj
        self.d.qpos[:] = qpos
        mj.mj_kinematics(self.m, self.d)
        xp = self.d.geom_xpos
        a, b = self.pairs[:, 0], self.pairs[:, 1]
        cd = np.linalg.norm(xp[a] - xp[b], axis=1) - self.rb[a] - self.rb[b]
        best, best_prim, arg = DISTMAX, DISTMAX, None
        for k in np.nonzero(cd < DISTMAX)[0]:
            dist = mj.mj_geomDistance(self.m, self.d, int(a[k]), int(b[k]), DISTMAX, None)
            if dist < best:
                best, arg = dist, k
            if self.prim[k] and dist < best_prim:
                best_prim = dist
        pair = None if arg is None else (self.bn(int(a[arg])), self.bn(int(b[arg])))
        return float(best), float(best_prim), pair


_W: dict = {}


def _init(args: dict):
    sys.path.insert(0, str(PROJ))
    from learn.common import setup_env_vars
    setup_env_vars(1)
    _W.clear()
    _W["a"] = args


def _setup():
    if "env" in _W:
        return
    a = _W["a"]
    from learn.common import get_sim, make_env_retry, make_perturb
    sim = get_sim("so101sim")
    task, m = a["task"], a["method"]
    render = True
    if m == "student":
        from learn.policy import LearnedPolicy
        pol = LearnedPolicy(a["ckpt"], device="cpu", n_exec=a.get("n_exec"), num_threads=1, task=task)
        size, cams = tuple(pol.image_size), tuple(pol.cameras)
    elif m in BASELINE_METHODS:
        sys.path.insert(0, str(PROJ / "baseline"))
        from calib import calibration_from_layout
        from policy import Params, VisualIKPolicy
        pol = VisualIKPolicy(task, calibration_from_layout(), Params(**BASELINE_METHODS[m]))
        size = None
        cams = ("front", "left_wrist", "right_wrist") if task == "sort" else ("front", "right_wrist")
    elif m == "teacher":
        from learn.evaluate import ExpertPolicy
        pol = ExpertPolicy(task)
        size, cams, render = (96, 128), ("front",), bool(a.get("sheets"))
    else:
        raise ValueError(m)
    env = make_env_retry(sim, task=task, image_size=size, cameras=cams, perturb=make_perturb(sim, a["condition"]),
                         max_steps=a.get("max_steps"), render=render)
    _W.update(env=env, pol=pol, cams=cams, clr=ArmClearance(env.unwrapped.model))


def _contact_stats(u, cube_gid, robot_gids, table_gid):
    """EVALUATOR-SIDE: max penetration depth (m) per contact category at this instant."""
    d = u.data
    out = {"robot_cube": 0.0, "cube_table": 0.0, "cube_cube": 0.0, "robot_table": 0.0}
    cubes = set(cube_gid.values())
    for i in range(d.ncon):
        c = d.contact[i]
        g1, g2, pen = c.geom1, c.geom2, -float(c.dist)
        if pen <= 0:
            continue
        s = {g1, g2}
        if s & cubes and s & robot_gids:
            k = "robot_cube"
        elif s & cubes and table_gid in s:
            k = "cube_table"
        elif len(s & cubes) == 2:
            k = "cube_cube"
        elif table_gid in s and s & robot_gids:
            k = "robot_table"
        else:
            continue
        out[k] = max(out[k], pen)
    return out


def run_episode(seed: int) -> dict:
    t0 = time.time()
    try:
        _setup()
    except Exception:
        return {"seed": seed, "success": False, "steps": -1, "error": traceback.format_exc()}
    env, pol, clr, a = _W["env"], _W["pol"], _W["clr"], _W["a"]
    u = env.unwrapped
    try:
        obs, info = env.reset(seed=seed)
        if hasattr(pol, "bind_env"):
            pol.bind_env(env)
        pol.reset()
        cubes = list(u.active_cubes)
        robot_gids = set(u.robot_gids["left"]) | set(u.robot_gids["right"])
        rec = {"hull": [], "box": [], "pairs": {}, "pen": {"robot_cube": 0.0, "cube_table": 0.0, "cube_cube": 0.0,
                                                          "robot_table": 0.0},
               "vmax": {c: 0.0 for c in cubes}, "jump": {c: 0.0 for c in cubes}, "minbot": {c: 1.0 for c in cubes},
               "flight_vxy": {c: 0.0 for c in cubes}, "flight_steps": {c: 0 for c in cubes},
               "last_touch_bottom": {c: None for c in cubes}, "left_dev": 0.0}
        prev = {c: info["priv"][f"{c}_pos"].copy() for c in cubes}
        home_left = None
        sheets = [] if a.get("sheets") and seed in a["sheets"] else None

        def log(info):
            pv = info["priv"]
            h, bx, pair = clr(u.data.qpos)
            rec["hull"].append(h)
            rec["box"].append(bx)
            if pair is not None and h < 0.01:
                rec["pairs"][f"{pair[0]}|{pair[1]}"] = rec["pairs"].get(f"{pair[0]}|{pair[1]}", 0) + 1
            pen = _contact_stats(u, u.cube_gid, robot_gids, u.table_gid)
            for k, v in pen.items():
                rec["pen"][k] = max(rec["pen"][k], v)
            for c in cubes:
                v = np.asarray(pv[f"{c}_linvel"])
                rec["vmax"][c] = max(rec["vmax"][c], float(np.linalg.norm(v)))
                p = np.asarray(pv[f"{c}_pos"])
                rec["jump"][c] = max(rec["jump"][c], float(np.linalg.norm(p - prev[c])))
                prev[c] = p.copy()
                bz = float(pv[f"{c}_bottom_z"])
                rec["minbot"][c] = min(rec["minbot"][c], bz)
                touched = bool(pv[f"left_touch_{c}"] or pv[f"right_touch_{c}"])
                on_other = bool(pv.get("cubes_touch")) and c == "red" and a["task"] == "stack"
                if touched:
                    rec["last_touch_bottom"][c] = bz
                elif bz > 0.01 and not on_other:
                    rec["flight_steps"][c] += 1
                    rec["flight_vxy"][c] = max(rec["flight_vxy"][c], float(np.linalg.norm(v[:2])))

        log(info)
        q0 = np.asarray(info["priv"]["q_true"])[:6].copy()
        steps, success, done = 0, False, False
        while not done:
            seq = np.asarray(pol.get_action(obs), np.float32).reshape(-1, 12)
            for act in seq:
                obs, _, term, trunc, info = env.step(act)
                steps += 1
                success = success or bool(info.get("success", False))
                log(info)
                if a["task"] != "sort":  # single-arm tasks: how far does the idle LEFT arm move?
                    rec["left_dev"] = max(rec["left_dev"], float(np.abs(np.asarray(info["priv"]["q_true"])[:5]
                                                                        - q0[:5]).max()))
                if sheets is not None and steps % a.get("sheet_every", 20) == 0:
                    sheets.append((steps, {c: obs["images"][c] for c in _W["cams"]}))
                done = bool(term or trunc)
                if done:
                    break
        hull, box = np.asarray(rec["hull"]), np.asarray(rec["box"])
        out = {"seed": seed, "success": success, "steps": steps, "time": time.time() - t0,
               "min_hull": float(hull.min()), "min_box": float(box.min()),
               "n_hull_pen": int((hull < 0).sum()), "n_hull_lt1cm": int((hull < 0.01).sum()),
               "n_box_pen": int((box < 0).sum()), "n_box_lt1cm": int((box < 0.01).sum()),
               "close_pairs": rec["pairs"], "pen_max_mm": {k: round(1000 * v, 2) for k, v in rec["pen"].items()},
               "vmax": rec["vmax"], "jump_max_m": rec["jump"], "min_bottom_z": rec["minbot"],
               "flight_vxy_max": rec["flight_vxy"], "flight_steps": rec["flight_steps"],
               "last_touch_bottom_z": rec["last_touch_bottom"], "left_arm_max_dev_rad": rec["left_dev"],
               "final": {c: np.asarray(info["priv"][f"{c}_pos"]).round(4).tolist() for c in cubes}}
        if sheets:
            out["sheet"] = _save_sheet(sheets, seed, success)
        return out
    except Exception:
        return {"seed": seed, "success": False, "steps": -1, "error": traceback.format_exc()}


def _save_sheet(frames, seed, success):
    import cv2
    a = _W["a"]
    tiles = []
    for t, ims in frames:
        row = []
        for c, im in ims.items():
            im = cv2.resize(im, (160, 120), interpolation=cv2.INTER_AREA)
            cv2.putText(im, f"{c[:5]} t={t}", (2, 10), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 0), 1)
            row.append(im)
        tiles.append(np.concatenate(row, 1))
    ncol = 4
    while len(tiles) % ncol:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.concatenate([np.concatenate(tiles[i:i + ncol], 1) for i in range(0, len(tiles), ncol)], 0)
    p = OUT / "sheets" / f"{a['tag']}_{seed}_{'ok' if success else 'fail'}.jpg"
    p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(p), grid[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])
    return str(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=["student", "teacher"] + sorted(BASELINE_METHODS))
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--n-exec", type=int, default=None)
    ap.add_argument("--task", required=True)
    ap.add_argument("--condition", required=True)
    ap.add_argument("--seeds", default="100000:100030")
    ap.add_argument("--seed-list", default=None, help="comma-separated explicit seeds (overrides --seeds)")
    ap.add_argument("--max-steps", type=int, default=None, help="override env max_steps (sensitivity analysis only)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--sheets", default="", help="comma-separated seeds to save contact sheets for")
    ap.add_argument("--sheet-every", type=int, default=20)
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    if a.seed_list:
        seeds = [int(s) for s in a.seed_list.split(",") if s]
    else:
        lo, hi = (int(x) for x in a.seeds.split(":"))
        seeds = list(range(lo, hi))
    args = dict(method=a.method, ckpt=a.ckpt, n_exec=a.n_exec, task=a.task, condition=a.condition,
                max_steps=a.max_steps, sheets=[int(s) for s in a.sheets.split(",") if s], sheet_every=a.sheet_every,
                tag=a.tag)
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    nw = max(1, min(a.workers, 6, len(seeds)))
    with mp.get_context("spawn").Pool(nw, initializer=_init, initargs=(args,)) as pool:
        res = sorted(pool.map(run_episode, seeds, chunksize=1), key=lambda r: r["seed"])
    errs = [r for r in res if "error" in r]
    for r in errs[:3]:
        print(f"seed {r['seed']} ERROR\n{r['error']}", flush=True)
    ok = [r for r in res if "error" not in r]
    summ = {"tag": a.tag, "args": args, "n": len(res), "errors": len(errs),
            "successes": sum(r["success"] for r in ok),
            "eps_hull_pen": sum(r["n_hull_pen"] > 0 for r in ok), "eps_hull_lt1cm": sum(r["n_hull_lt1cm"] > 0 for r in ok),
            "eps_box_pen": sum(r["n_box_pen"] > 0 for r in ok), "eps_box_lt1cm": sum(r["n_box_lt1cm"] > 0 for r in ok),
            "wall_s": time.time() - t0, "episodes": res}
    path = OUT / f"{a.tag}.json"
    with open(path, "w") as f:
        json.dump(summ, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print(f"{a.tag}: success {summ['successes']}/{len(res)} errors {len(errs)} | episodes with arm hull penetration "
          f"{summ['eps_hull_pen']}, hull<1cm {summ['eps_hull_lt1cm']}, box penetration {summ['eps_box_pen']}, "
          f"box<1cm {summ['eps_box_lt1cm']} | {summ['wall_s']:.0f}s -> {path}", flush=True)


if __name__ == "__main__":
    main()
