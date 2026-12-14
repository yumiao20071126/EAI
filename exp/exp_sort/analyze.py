"""exp_sort analysis tool (analysis only; never used for training or selection on test seeds).

Closed-loop rollouts of a sort policy (same execution semantics as learn.evaluate: every action returned by
get_action is executed) with per-step PRIVILEGED logging, used only to diagnose failures:
  * arm-arm clearance: min signed distance between the visual meshes of the left and right arm
    (mujoco.mj_geomDistance on convex hulls; robot-robot contacts are disabled in the sim, so arms can pass through
    each other -- a negative distance would be a collision on hardware)
  * per-cube outcome: never lifted / still held at the end / outside its box / in its box
  * contact sheets (front | left wrist | right wrist) of failed episodes

Usage (from /home/qhhu/yushi/proj, MUJOCO_GL=egl):
  python exp/exp_sort/analyze.py online --ckpt <ckpt> --condition nominal --seed-start 50100 --num-episodes 50 \
      --workers 6 --out exp/exp_sort/analysis/<tag> [--sheets 8]
  python exp/exp_sort/analyze.py online --policy expert ...
  python exp/exp_sort/analyze.py offline --data-dir exp/exp_sort/main/data/iter1 --out ...   (stored q_true)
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
sys.path.insert(0, str(PROJ))
os.environ.setdefault("MUJOCO_GL", "egl")

DISTMAX = 0.05


class ArmClearance:
    """Min signed distance between left-arm and right-arm geoms (all link meshes + collision boxes)."""

    def __init__(self, model):
        import mujoco
        self.mj = mujoco
        self.m = model
        self.d = mujoco.MjData(model)
        name = lambda g: mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[g]) or ""
        L = [g for g in range(model.ngeom) if name(g).startswith("left/")]
        R = [g for g in range(model.ngeom) if name(g).startswith("right/")]
        self.pairs = np.array([(a, b) for a in L for b in R], np.int64)
        # primitive collision boxes only (pads, palm, housing, jaw/wrist hulls: lie inside the real gripper volume)
        prim = lambda g: model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH
        self.prim_mask = np.array([prim(a) and prim(b) for a, b in self.pairs], bool)
        self.rb = model.geom_rbound.copy()
        self.arm_qadr = np.concatenate([[model.jnt_qposadr[model.joint(f"{s}/{j}").id] for j in
                                         ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll",
                                          "gripper")] for s in ("left", "right")]).astype(np.int64)
        self.pair_names = None

    def from_qpos(self, qpos):
        self.d.qpos[:] = qpos
        return self._compute()

    def from_q12(self, q12):
        self.d.qpos[self.arm_qadr] = q12
        return self._compute()

    def _compute(self):
        mj = self.mj
        mj.mj_kinematics(self.m, self.d)
        xp = self.d.geom_xpos
        a, b = self.pairs[:, 0], self.pairs[:, 1]
        cd = np.linalg.norm(xp[a] - xp[b], axis=1) - self.rb[a] - self.rb[b]
        cand = np.nonzero(cd < DISTMAX)[0]
        best, arg, best_prim = DISTMAX, None, DISTMAX
        for k in cand:
            dist = mj.mj_geomDistance(self.m, self.d, int(a[k]), int(b[k]), DISTMAX, None)
            if dist < best:
                best, arg = dist, k
            if self.prim_mask[k] and dist < best_prim:
                best_prim = dist
        self.last_prim = float(best_prim)
        if arg is None:
            return float(best), None
        bn = lambda g: self.mj.mj_id2name(self.m, self.mj.mjtObj.mjOBJ_BODY, self.m.geom_bodyid[g])
        return float(best), (bn(int(a[arg])), bn(int(b[arg])))


# ----------------------------------------------------------------------------- online rollouts
_W = {}


def _init(args_dict):
    from learn.common import setup_env_vars
    setup_env_vars(1)
    _W.clear()
    _W["args"] = args_dict


def _setup():
    a = _W["args"]
    if "env" in _W:
        return
    from learn.common import get_sim, make_env_retry, make_perturb
    sim = get_sim("so101sim")
    if a["policy"] == "learned":
        from learn.policy import LearnedPolicy
        pol = LearnedPolicy(a["ckpt"], device="cpu", n_exec=a.get("n_exec"), num_threads=1, task="sort")
        cams, size = tuple(pol.cameras), tuple(pol.image_size)
    else:
        from learn.evaluate import ExpertPolicy
        pol = ExpertPolicy("sort")
        cams, size = ("front", "left_wrist", "right_wrist"), (96, 128)
    _W["policy"] = pol
    _W["cams"] = cams
    _W["env"] = make_env_retry(sim, task="sort", image_size=size, cameras=cams,
                               perturb=make_perturb(sim, a["condition"]), max_steps=None,
                               render=(a["policy"] == "learned"))
    _W["clr"] = ArmClearance(_W["env"].unwrapped.model)


def _cube_summary(tr, cube, box, arm):
    from so101sim import layout as L
    pos = np.array(tr[f"{cube}_pos"])
    bz = np.array(tr[f"{cube}_bottom_z"])
    held = np.array(tr[f"{arm}_grasp_{cube}"])
    out = {
        "max_bottom_z": float(bz.max()),
        "lifted": bool(bz.max() > 0.02),
        "ever_grasped": bool(held.any()),
        "held_at_end": bool(held[-1]),
        "final_pos": pos[-1].round(4).tolist(),
        "final_in_box": bool(L.in_box(pos[-1], box)),
        "final_on_table": bool(bz[-1] < 0.006),
        "off_table": bool(pos[-1][2] < -0.01),
        "wrong_arm_touch": bool(np.any(tr[f"{'left' if arm == 'right' else 'right'}_touch_{cube}"])),
    }
    if out["final_in_box"] and out["final_on_table"] and not out["held_at_end"]:
        out["outcome"] = "placed_ok"
    elif out["held_at_end"]:
        out["outcome"] = "held_at_end"
    elif not out["lifted"]:
        out["outcome"] = "never_lifted"
    elif out["final_in_box"]:
        out["outcome"] = "in_box_not_resting"
    else:
        out["outcome"] = "outside_box"
    return out


def run_episode(job):
    seed = job["seed"]
    try:
        _setup()
        env, pol, clr, cams = _W["env"], _W["policy"], _W["clr"], _W["cams"]
        a = _W["args"]
        obs, info = env.reset(seed=seed)
        if hasattr(pol, "bind_env"):
            pol.bind_env(env)
        pol.reset()
        keys = ["red_pos", "green_pos", "red_bottom_z", "green_bottom_z", "left_grasp_green", "right_grasp_red",
                "left_grasp_red", "right_grasp_green", "left_touch_red", "right_touch_green", "left_touch_green",
                "right_touch_red", "left_ee_pos", "right_ee_pos"]
        tr = {k: [] for k in keys}
        tr["arm_dist"], tr["prim_dist"], tr["q_true"], tr["action"] = [], [], [], []
        frames = []
        steps, success, done = 0, False, False
        closest = (DISTMAX, None)
        sheet_every = max(1, int(a.get("sheet_every", 20)))

        def log(info):
            nonlocal closest
            pv = info["priv"] if "priv" in info else env.unwrapped.priv_state()
            for k in keys:
                tr[k].append(np.asarray(pv[k], np.float32).copy())
            dist, pair = clr.from_qpos(env.unwrapped.data.qpos)
            tr["arm_dist"].append(dist)
            tr["prim_dist"].append(clr.last_prim)
            tr["q_true"].append(np.asarray(pv["q_true"], np.float32).copy())
            if dist < closest[0]:
                closest = (dist, pair)

        log(info)
        if a.get("sheets"):
            frames.append((0, [obs["images"][c].copy() for c in cams]))
        while not done:
            seq = np.asarray(pol.get_action(obs), np.float32).reshape(-1, 12)
            for act in seq:
                obs, _, term, trunc, info = env.step(act)
                tr["action"].append(act)
                steps += 1
                success = success or bool(info.get("success", False))
                log(info)
                if a.get("sheets") and steps % sheet_every == 0:
                    frames.append((steps, [obs["images"][c].copy() for c in cams]))
                done = bool(term or trunc)
                if done:
                    break
        d = np.asarray(tr["arm_dist"])
        res = {"seed": seed, "success": success, "steps": steps,
               "min_arm_dist": float(d.min()), "closest_pair": closest[1],
               "n_pen_steps": int((d < 0).sum()), "n_close1cm_steps": int((d < 0.01).sum()),
               "min_prim_dist": float(np.min(tr["prim_dist"])), "n_prim_pen_steps": int((np.asarray(tr["prim_dist"]) < 0).sum()),
               "first_pen_step": int(np.argmax(d < 0)) if (d < 0).any() else -1,
               "red": _cube_summary(tr, "red", "right", "right"),
               "green": _cube_summary(tr, "green", "left", "left")}
        outd = Path(a["out"])
        np.savez_compressed(outd / "traces" / f"ep_{a['condition']}_{seed}.npz",
                            **{k: np.asarray(v) for k, v in tr.items()}, success=success, steps=steps)
        if a.get("sheets") and not success and frames:
            _write_sheet(frames, outd / "sheets" / f"fail_{a['condition']}_{seed}.jpg", res)
            res["sheet"] = True
        return res
    except Exception:
        return {"seed": seed, "error": traceback.format_exc()}


def _write_sheet(frames, path, res, max_frames=30):
    import cv2
    if len(frames) > max_frames:
        idx = np.linspace(0, len(frames) - 1, max_frames).round().astype(int)
        frames = [frames[i] for i in idx]
    tiles = []
    for t, ims in frames:
        col = np.concatenate([cv2.resize(im, (256, 192), interpolation=cv2.INTER_NEAREST) for im in ims], 0)
        col = np.ascontiguousarray(col)
        cv2.putText(col, f"t={t}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        tiles.append(col)
    ncol = 6
    while len(tiles) % ncol:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.concatenate(tiles[i:i + ncol], 1) for i in range(0, len(tiles), ncol)]
    sheet = np.concatenate(rows, 0)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), sheet[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])


def online(args):
    out = Path(args.out)
    (out / "traces").mkdir(parents=True, exist_ok=True)
    seeds = list(range(args.seed_start, args.seed_start + args.num_episodes))
    ad = vars(args).copy()
    t0 = time.time()
    if args.workers <= 1:
        _init(ad)
        res = [run_episode({"seed": s}) for s in seeds]
    else:
        with mp.get_context("spawn").Pool(args.workers, initializer=_init, initargs=(ad,)) as pool:
            res = list(pool.imap_unordered(run_episode, [{"seed": s} for s in seeds]))
    res.sort(key=lambda r: r["seed"])
    summarize(res, out, args, time.time() - t0)


def summarize(res, out, args, wall):
    from collections import Counter
    ok = [r for r in res if "error" not in r]
    err = [r for r in res if "error" in r]
    for r in err:
        print("ERROR", r["seed"], r["error"][-600:])
    n = len(ok)
    succ = [r for r in ok if r["success"]]
    s = {"policy": args.policy, "ckpt": getattr(args, "ckpt", None), "condition": args.condition,
         "seeds": [args.seed_start, args.seed_start + args.num_episodes - 1], "episodes": n,
         "successes": len(succ), "success_rate": len(succ) / max(1, n),
         "avg_steps_success": float(np.mean([r["steps"] for r in succ])) if succ else None,
         "episodes_with_arm_penetration": sum(r["n_pen_steps"] > 0 for r in ok),
         "episodes_with_arm_clearance_below_1cm": sum(r["n_close1cm_steps"] > 0 for r in ok),
         "episodes_with_gripper_box_penetration": sum(r["n_prim_pen_steps"] > 0 for r in ok),
         "min_arm_dist_median": float(np.median([r["min_arm_dist"] for r in ok])) if ok else None,
         "red_outcomes": dict(Counter(r["red"]["outcome"] for r in ok)),
         "green_outcomes": dict(Counter(r["green"]["outcome"] for r in ok)),
         "fail_red_outcomes": dict(Counter(r["red"]["outcome"] for r in ok if not r["success"])),
         "fail_green_outcomes": dict(Counter(r["green"]["outcome"] for r in ok if not r["success"])),
         "penetration_pairs": dict(Counter(str(r["closest_pair"]) for r in ok if r["n_pen_steps"] > 0)),
         "errors": len(err), "wall_time_s": wall, "per_episode": ok}
    json.dump(s, open(out / f"summary_{args.condition}.json", "w"), indent=1, default=str)
    print(json.dumps({k: v for k, v in s.items() if k != "per_episode"}, indent=1, default=str))
    print("failed episodes:")
    for r in ok:
        if not r["success"]:
            print(f"  seed {r['seed']} steps {r['steps']} red={r['red']['outcome']} green={r['green']['outcome']} "
                  f"min_arm_dist={r['min_arm_dist']:.3f} pen_steps={r['n_pen_steps']} "
                  f"red_final={r['red']['final_pos']} green_final={r['green']['final_pos']}")
    pen = [r for r in ok if r["n_pen_steps"] > 0]
    if pen:
        print("episodes with arm-arm penetration:")
        for r in pen:
            print(f"  seed {r['seed']} success={r['success']} pen_steps={r['n_pen_steps']} first={r['first_pen_step']} "
                  f"min={r['min_arm_dist']:.3f} pair={r['closest_pair']}")


# ----------------------------------------------------------------------------- offline (stored q_true)
def offline(args):
    from so101sim import make_env, PerturbConfig
    env = make_env(task="sort", image_size=(96, 128), perturb=PerturbConfig.none(), render=False)
    env.reset(seed=0)
    clr = ArmClearance(env.unwrapped.model)
    files = sorted(Path(args.data_dir).glob("ep_*.npz"))
    rows = []
    for f in files:
        with np.load(f) as z:
            keys = [str(k) for k in z["aux_keys"]]
            sizes = [int(s) for s in z["aux_sizes"]]
            offs = np.concatenate([[0], np.cumsum(sizes)])
            i = keys.index("q_true")
            q = z["aux"][:, offs[i]:offs[i + 1]]
            src = z["src"] if "src" in z else np.zeros(len(q), np.uint8)
            dp, prim = [], []
            for qq in q:
                dp.append(clr.from_q12(qq))
                prim.append(clr.last_prim)
            dist = np.array([x[0] for x in dp])
            prim = np.array(prim)
            k = int(np.argmin(dist))
            ee = {}
            for key in ("left_ee_pos", "right_ee_pos", "red_pos", "green_pos"):
                j = keys.index(key)
                ee[key] = np.round(z["aux"][k, offs[j]:offs[j + 1]], 3).tolist()
            rows.append({"file": f.name, "success": bool(z["success"]), "steps": int(z["steps"]),
                         "actor": str(z["actor"]), "min_arm_dist": float(dist.min()),
                         "n_pen_steps": int((dist < 0).sum()), "student_frac": float(np.mean(src)),
                         "min_prim_dist": float(prim.min()), "n_prim_pen_steps": int((prim < 0).sum()),
                         "argmin_step": k, "pair": dp[k][1], "src_at_min": int(src[k]), **ee})
    n = len(rows)
    pen = [r for r in rows if r["n_pen_steps"] > 0]
    s = {"data_dir": args.data_dir, "episodes": n, "episodes_with_arm_penetration": len(pen),
         "episodes_with_gripper_box_penetration": sum(r["n_prim_pen_steps"] > 0 for r in rows),
         "min_arm_dist_median": float(np.median([r["min_arm_dist"] for r in rows])) if rows else None,
         "pen_rows": pen}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    json.dump({**s, "rows": rows}, open(out / f"offline_{Path(args.data_dir).name}.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in s.items() if k != "pen_rows"}, indent=1))
    for r in pen[:20]:
        print("  ", r)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    o = sub.add_parser("online")
    o.add_argument("--policy", default="learned", choices=["learned", "expert"])
    o.add_argument("--ckpt", default=None)
    o.add_argument("--n-exec", type=int, default=None)
    o.add_argument("--condition", default="nominal")
    o.add_argument("--seed-start", type=int, default=50100)
    o.add_argument("--num-episodes", type=int, default=20)
    o.add_argument("--workers", type=int, default=6)
    o.add_argument("--out", required=True)
    o.add_argument("--sheets", type=int, default=1)
    o.add_argument("--sheet-every", type=int, default=20)
    f = sub.add_parser("offline")
    f.add_argument("--data-dir", required=True)
    f.add_argument("--out", required=True)
    args = ap.parse_args()
    assert not (args.mode == "online" and 100000 <= args.seed_start < 100100), "never analyse on test seeds"
    online(args) if args.mode == "online" else offline(args)
