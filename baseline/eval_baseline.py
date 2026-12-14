"""Evaluate the rule-based visual-IK baseline.

  python eval_baseline.py --task lift --condition nominal --seeds 100000:100100 --workers 8

Writes proj/results/baseline_visual_ik_<task>_<condition>.json (SPEC schema + per-episode diagnostics) and,
optionally, videos of a few failures to proj/baseline/media/.
The policy only receives obs (images + reported joint state).  info["priv"] is read HERE, after each step,
exclusively for logging / failure analysis.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import sys
import time

os.environ.setdefault("MUJOCO_GL", "egl")
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import numpy as np  # noqa: E402

RESULTS_DIR = os.path.join(os.path.dirname(HERE), "results")
MEDIA_DIR = os.path.join(HERE, "media")


def _cams_for(task):
    return ("front", "left_wrist", "right_wrist") if task == "sort" else ("front", "right_wrist")


def run_episode(env, policy, seed, record_video=False, video_stride=2):
    from so101sim import layout as L
    obs, info = env.reset(seed=seed)
    policy.reset()
    priv0 = info["priv"]
    frames = []
    ever_grasp = {"red": False, "green": False}
    max_red_bottom = 0.0
    steps, success = 0, False
    done = False
    t0 = time.time()
    last_priv = priv0
    while not done:
        n_w = len(policy.diag["wrist"])
        acts = policy.get_action(obs)
        for w in policy.diag["wrist"][n_w:]:  # evaluator-side annotation (policy never sees it)
            w["true"] = last_priv[f"{w['color']}_pos"][:2].tolist()
        for a in acts:
            obs, r, term, trunc, info = env.step(a)
            steps += 1
            pv = info["priv"]
            last_priv = pv
            for c in ("red", "green"):
                if pv.get(f"left_grasp_{c}") or pv.get(f"right_grasp_{c}"):
                    ever_grasp[c] = True
            max_red_bottom = max(max_red_bottom, env.unwrapped.cube_bottom_z("red"))
            if record_video and steps % video_stride == 0:
                frames.append(_video_frame(obs))
            if term or trunc:
                success = bool(info["success"])
                done = True
                break
    pv = info["priv"]
    # ---- diagnostics (ground truth used for analysis only)
    diag = policy.diag
    out = dict(seed=int(seed), success=success, steps=steps, wall=time.time() - t0, ever_grasp=ever_grasp,
               max_red_bottom=max_red_bottom, events=[(int(t), m) for t, m in policy.events])
    front_err = {}
    for c, e in diag["front"].items():
        if e is None:
            front_err[c] = None
        else:
            front_err[c] = float(np.linalg.norm(np.array(e["xy"]) - priv0[f"{c}_pos"][:2]))
    out["front_err_cm"] = {c: (None if v is None else round(100 * v, 2)) for c, v in front_err.items()}
    out["wrist"] = diag["wrist"]
    out["wrist_err_cm"] = []
    for w in diag["wrist"]:
        c = w["color"]
        if w["est"] is not None and w.get("true") is not None:
            out["wrist_err_cm"].append(round(100 * float(np.linalg.norm(np.array(w["est"]) - w["true"])), 2))
    out["grasp_q"] = diag["grasp_q"]
    out["attempts"] = diag["attempts"]
    out["final"] = {c: pv[f"{c}_pos"].round(4).tolist() for c in env.unwrapped.active_cubes}
    out["category"] = "success" if success else classify_failure(env, policy, out, pv)
    if record_video:
        out["_frames"] = frames
    return out


def classify_failure(env, policy, ep, pv):
    from so101sim import layout as L
    task = env.unwrapped.task
    fe = ep["front_err_cm"]
    cubes = ("red",) if task == "lift" else ("red", "green")
    if any(fe.get(c) is None for c in cubes):
        return "perception_miss"
    if task == "lift":
        if not ep["ever_grasp"]["red"]:
            return "missed_grasp"
        return "dropped"
    if task == "stack":
        if not ep["ever_grasp"]["red"]:
            return "missed_grasp"
        pr, pg = pv["red_pos"], pv["green_pos"]
        if pv.get("right_grasp_red"):
            return "not_released_or_timeout"
        if pr[2] < pv["red_half"] + 0.01:
            dxy = np.linalg.norm(pr[:2] - pg[:2])
            return "misplaced_on_table" if dxy > 0.02 else "dropped"
        return "misplaced_on_green"
    if task == "sort":
        ok_r = L.in_box(pv["red_pos"], "right")
        ok_g = L.in_box(pv["green_pos"], "left")
        bad = []
        for c, ok in (("red", ok_r), ("green", ok_g)):
            if ok:
                continue
            if not ep["ever_grasp"][c]:
                bad.append(f"missed_grasp_{c}")
            else:
                bad.append(f"misplaced_{c}")
        return "+".join(bad) if bad else "not_settled_or_timeout"
    return "other"


def _video_frame(obs):
    import cv2
    f = obs["images"]["front"]
    ws = [obs["images"][k] for k in ("left_wrist", "right_wrist") if k in obs["images"]]
    h = 240
    tiles = [cv2.resize(f, (320, 240))] + [cv2.resize(w, (320, 240)) for w in ws]
    return np.concatenate(tiles, axis=1)


def save_video(frames, path, fps=10):
    import cv2
    os.makedirs(os.path.dirname(path), exist_ok=True)
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        vw.write(np.ascontiguousarray(f[..., ::-1]))
    vw.release()


# ------------------------------------------------------------------------------------------- workers
_ENV = None
_POL = None


METHODS = {
    # full controller: front-camera localisation + wrist-camera (eye-in-hand) re-localisation + retries
    "rule_based": {},
    # previous-team style open-loop design: front-camera localisation + IK + staged grasp/place only
    # (proprioceptive grasp check, front-camera re-detection, stack verification and retries stay ON)
    "rule_based_front": {"use_wrist": False, "wrist_place_refine": False},
}


def make_perturb(condition):
    from so101sim import PerturbConfig
    if condition == "nominal":
        return PerturbConfig.none()
    if condition == "real_perturb":
        return PerturbConfig.real()
    if condition == "hard_perturb":
        hard_ready = os.path.join(os.path.dirname(HERE), "so101sim", "HARD_READY")
        if not os.path.exists(hard_ready) or not hasattr(PerturbConfig, "hard"):
            raise RuntimeError("hard_perturb requested but so101sim/HARD_READY / PerturbConfig.hard() not available")
        return PerturbConfig.hard()
    raise ValueError(condition)


def _make_env_retry(task, pert, tries=8):
    from so101sim import make_env
    last = None
    for k in range(tries):
        try:
            return make_env(task, image_size=None, cameras=_cams_for(task), perturb=pert)
        except Exception as e:  # EGL context creation can fail transiently when GPU memory is scarce
            last = e
            time.sleep(5 + 5 * k)
    raise RuntimeError(f"env creation failed after {tries} tries: {last}")


_VID = {"limit": 0, "name": "", "first": None, "n_fail": 0}


def _init_worker(task, condition, params_json, video_limit=0, video_name="", first_seed=None):
    global _ENV, _POL
    from calib import calibration_from_layout
    from policy import Params, VisualIKPolicy
    _ENV = _make_env_retry(task, make_perturb(condition))
    params = Params(**json.loads(params_json)) if params_json else Params()
    _POL = VisualIKPolicy(task, calibration_from_layout(), params)
    _VID.update(limit=video_limit, name=video_name, first=first_seed, n_fail=0)


def _run_seed(args):
    """Runs one episode; videos (failures up to the per-worker limit, + the first seed if it succeeded) are
    written by the worker itself so that frames never travel through the process pool."""
    seed, video = args
    ep = run_episode(_ENV, _POL, seed, record_video=video)
    frames = ep.pop("_frames", None)
    if frames:
        path = None
        if not ep["success"] and _VID["n_fail"] < _VID["limit"]:
            _VID["n_fail"] += 1
            path = os.path.join(MEDIA_DIR, f"{_VID['name']}_seed{seed}_{ep['category']}.mp4")
        elif ep["success"] and seed == _VID["first"]:
            path = os.path.join(MEDIA_DIR, f"{_VID['name']}_seed{seed}_ok.mp4")
        if path:
            save_video(frames, path)
            ep["video"] = os.path.relpath(path, HERE)
    return ep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="lift", choices=["lift", "stack", "sort"])
    ap.add_argument("--condition", default="nominal", choices=["nominal", "real_perturb", "hard_perturb"])
    ap.add_argument("--method", default="rule_based", choices=sorted(METHODS))
    ap.add_argument("--seeds", default="50000:50020")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default=None)
    ap.add_argument("--params", default="", help="JSON dict overriding policy.Params fields")
    ap.add_argument("--videos", type=int, default=0, help="save videos of up to N failures (+1 success)")
    ap.add_argument("--video_all", action="store_true")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    lo, hi = [int(x) for x in a.seeds.split(":")]
    seeds = list(range(lo, hi))
    is_test = lo >= 100000
    from policy import Params
    pdict = dict(METHODS[a.method])
    pdict.update(json.loads(a.params) if a.params else {})
    a.params = json.dumps(pdict)
    full_params = dataclasses.asdict(Params(**pdict))
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    rec = a.videos > 0 or a.video_all
    t0 = time.time()
    vname = f"{a.method}_{a.task}_{a.condition}{a.tag}" + ("" if is_test else "_val")
    vlimit = 10 ** 6 if a.video_all else a.videos
    with ctx.Pool(min(a.workers, 6), initializer=_init_worker,
                  initargs=(a.task, a.condition, a.params, vlimit, vname, lo)) as pool:
        eps = []
        for ep in pool.imap(_run_seed, [(s, rec) for s in seeds]):
            eps.append(ep)
            print(f"seed {ep['seed']} {'OK ' if ep['success'] else 'FAIL'} steps {ep['steps']:3d} "
                  f"cat {ep['category']:24s} front_err_cm {ep['front_err_cm']} grasp_q "
                  f"{[round(g, 3) for g in ep['grasp_q']]} att {ep['attempts']} ({ep['wall']:.1f}s)", flush=True)
    n = len(eps)
    succ = [e for e in eps if e["success"]]
    cats = {}
    for e in eps:
        cats[e["category"]] = cats.get(e["category"], 0) + 1
    fe = [v for e in eps for v in e["front_err_cm"].values() if v is not None]
    we = [v for e in eps for v in e["wrist_err_cm"]]
    summary = dict(
        method=a.method, task=a.task, condition=a.condition, seeds=[lo, hi - 1], episodes=n,
        successes=len(succ), success_rate=len(succ) / max(n, 1),
        avg_steps_success=float(np.mean([e["steps"] for e in succ])) if succ else None,
        avg_steps_all=float(np.mean([e["steps"] for e in eps])) if eps else None,
        train_info={"type": "rule-based (no training)",
                    "tuned_on_seeds": "[0, 50100) only, conditions nominal + real_perturb (hard_perturb never "
                                      "used for tuning)",
                    "method_overrides": METHODS[a.method], "params": full_params},
        failure_breakdown=cats,
        front_perception_err_cm=dict(median=float(np.median(fe)) if fe else None,
                                     p90=float(np.percentile(fe, 90)) if fe else None,
                                     max=float(np.max(fe)) if fe else None),
        wrist_refine_err_cm=dict(median=float(np.median(we)) if we else None,
                                 p90=float(np.percentile(we, 90)) if we else None),
        notes=(("Rule-based visual IK (full): HSV segmentation + nominal-extrinsics back-projection (front cam), "
                "wrist-camera (eye-in-hand) re-localisation before every grasp and of the stack support cube, "
                "numeric IK, staged grasp/place, proprioceptive grasp check, front-camera verification, retries.")
               if a.method == "rule_based" else
               ("Rule-based visual IK, front camera only (previous-team design): HSV segmentation + nominal-"
                "extrinsics back-projection, numeric IK, open-loop staged grasp/place; proprioceptive grasp check, "
                "front-camera re-detection/verification and retries kept.")) +
              " Uses only obs images + reported joint state; no privileged state. 480x640 images.",
        wall_time_s=time.time() - t0,
        episodes_detail=eps,
    )
    out = a.out or os.path.join(RESULTS_DIR, f"baseline_{a.method}_{a.task}_{a.condition}{a.tag}.json")
    if not is_test and a.out is None:
        out = os.path.join(HERE, "runs", f"val_{a.method}_{a.task}_{a.condition}{a.tag}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(summary, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print(f"\n{a.method} {a.task} {a.condition}: {len(succ)}/{n} = {len(succ) / max(n, 1):.2f}  breakdown {cats}  "
          f"front err cm median {summary['front_perception_err_cm']['median']}  wrist err cm "
          f"{summary['wrist_refine_err_cm']}  -> {out}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
