# Copied from exp/exp_stack/diag_eval.py (round 1) at 21:40 UTC; only OUT_DIR and the seed guard changed (val seeds only).
"""Closed-loop eval of a learned STACK policy with per-episode failure diagnostics from the privileged sim state.

Episode semantics are identical to learn.evaluate (policy.get_action(obs) -> [h,12], every returned action is executed,
episode ends on terminated/truncated); the privileged state is only READ for logging (never fed to the policy).
Writes exp/exp_stack/diag/<tag>.json (per-episode diagnostics + failure-mode counts) and optional contact sheets
(PNG, front|wrist frames) of failed episodes.  Diagnostic tool for val seeds only (never test seeds).

  $PY exp/r2_stack/diag_eval.py --ckpt exp/r2_stack/seed0/ckpt/iter6/ckpt_last.pt --condition nominal \
      --seed-start 50000 --num-episodes 50 --tag iter0_nom --num-sheets 4
"""
from __future__ import annotations

import dataclasses
import json
import multiprocessing as mp
import sys
import time
import traceback
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

PROJ = Path("/home/qhhu/yushi/proj")
sys.path.insert(0, str(PROJ))
from learn.common import get_sim, make_env_retry, make_perturb, setup_env_vars, write_json  # noqa: E402

OUT_DIR = PROJ / "exp" / "r2_stack" / "diag"


@dataclasses.dataclass
class Cfg:
    ckpt: str = ""
    condition: str = "nominal"
    seed_start: int = 50000
    num_episodes: int = 50
    num_workers: int = 4
    n_exec: Optional[int] = None
    temporal_ensemble: Optional[bool] = None
    te_m: float = 0.1
    te_window: Optional[int] = None
    tag: str = "diag"
    num_sheets: int = 0          # contact sheets for the first N failed seeds (in seed order of completion)
    sheet_frames: int = 16
    task: str = "stack"
    policy: str = "learned"      # learned | expert


_W: Dict = {}


def _init(cfg_d: Dict, env_kw: Dict):
    setup_env_vars(1)
    _W.clear()
    _W["cfg"] = Cfg(**cfg_d)
    _W["env_kw"] = env_kw


def _setup():
    cfg: Cfg = _W["cfg"]
    if "env" not in _W:
        sim = get_sim("so101sim")
        kw = _W["env_kw"]
        _W["env"] = make_env_retry(sim, task=cfg.task, image_size=kw["image_size"], cameras=kw["cameras"],
                                   perturb=make_perturb(sim, cfg.condition), max_steps=None)
    if "policy" not in _W:
        if cfg.policy == "expert":
            from learn.evaluate import ExpertPolicy
            _W["policy"] = ExpertPolicy(cfg.task)
        else:
            from learn.policy import LearnedPolicy
            _W["policy"] = LearnedPolicy(cfg.ckpt, device="cpu", n_exec=cfg.n_exec,
                                         temporal_ensemble=cfg.temporal_ensemble, te_m=cfg.te_m,
                                         te_window=cfg.te_window, num_threads=1, task=cfg.task)


def _tilt_deg(q) -> float:
    w, x, y, z = q
    # z-axis of the cube in world: third column of R
    zz = 1 - 2 * (x * x + y * y)
    return float(np.degrees(np.arccos(np.clip(zz, -1, 1))))


def _snap(env) -> Dict:
    u = env.unwrapped
    p = u.priv_state()
    return {
        "red": np.asarray(p["red_pos"], float), "green": np.asarray(p["green_pos"], float),
        "rh": float(p["red_half"]), "gh": float(p["green_half"]),
        "grasp": bool(p["right_grasp_red"]), "touch_red": bool(p["right_touch_red"] or p["left_touch_red"]),
        "touch_green": bool(p["right_touch_green"] or p["left_touch_green"]), "cubes_touch": bool(p["cubes_touch"]),
        "red_table": bool(p["red_table_contact"]), "green_table": bool(p["green_table_contact"]),
        "red_v": float(np.linalg.norm(p["red_linvel"])), "green_v": float(np.linalg.norm(p["green_linvel"])),
        "red_bottom": float(p["red_bottom_z"]), "green_tilt": _tilt_deg(p["green_quat"]),
        "red_tilt": _tilt_deg(p["red_quat"]), "ee": np.asarray(p["right_ee_pos"], float),
    }


def _classify(tr: List[Dict], success: bool) -> Dict:
    s0, sN = tr[0], tr[-1]
    hz = sN["rh"] + sN["gh"]
    ever_grasp = any(s["grasp"] for s in tr)
    first_grasp = next((i for i, s in enumerate(tr) if s["grasp"]), -1)
    max_bottom = max(s["red_bottom"] for s in tr)

    def on_green(s):
        return s["cubes_touch"] and (s["red"][2] - s["green"][2]) > hz - 0.008

    def dxy(s):
        return float(np.linalg.norm(s["red"][:2] - s["green"][:2]))

    def inst_ok(s):  # instantaneous stack success condition (env._check_success without the 10-step counter)
        return (dxy(s) < 0.015 and abs(s["red"][2] - s["green"][2] - hz) < 0.004 and s["cubes_touch"]
                and not s["touch_red"] and s["green_table"] and abs(s["green"][2] - s["gh"]) < 0.004
                and s["green_v"] < 0.05 and s["red_v"] < 0.05)

    on_g = [i for i, s in enumerate(tr) if on_green(s)]
    green_disp = float(np.linalg.norm(sN["green"][:2] - s0["green"][:2]))
    green_rest_end = sN["green_table"] and abs(sN["green"][2] - sN["gh"]) < 0.004
    d = {
        "ever_grasp": ever_grasp, "first_grasp_step": first_grasp, "max_red_bottom": max_bottom,
        "n_grasp_steps": int(sum(s["grasp"] for s in tr)),
        "grasp_episodes": int(sum(1 for i in range(1, len(tr)) if tr[i]["grasp"] and not tr[i - 1]["grasp"])),
        "ever_on_green": bool(on_g), "first_on_green_step": on_g[0] if on_g else -1,
        "min_dxy_on_green": float(min(dxy(tr[i]) for i in on_g)) if on_g else None,
        "ever_inst_ok": any(inst_ok(s) for s in tr), "n_inst_ok": int(sum(inst_ok(s) for s in tr)),
        "end_dxy": dxy(sN), "end_dz_err": float(sN["red"][2] - sN["green"][2] - hz), "end_on_green": on_green(sN),
        "end_grasp": sN["grasp"], "end_touch_red": sN["touch_red"], "end_red_table": sN["red_table"],
        "green_disp": green_disp, "green_tilt_end": sN["green_tilt"], "green_rest_end": bool(green_rest_end),
        "red_tilt_end": sN["red_tilt"], "touched_green_by_robot": any(s["touch_green"] for s in tr),
    }
    if success:
        mode = "success"
    elif not ever_grasp:
        mode = "no_grasp"
    elif green_disp > 0.015 or sN["green_tilt"] > 15 or not green_rest_end:
        mode = "green_disturbed"
    elif sN["grasp"]:
        mode = "still_holding"
    elif on_green(sN) and dxy(sN) >= 0.015:
        mode = "on_green_offset"
    elif on_green(sN) and sN["touch_red"]:
        mode = "on_green_robot_touching"
    elif on_green(sN):
        mode = "on_green_other"
    elif sN["red_table"]:
        mode = "red_on_table"
    else:
        mode = "other"
    d["mode"] = mode
    return d


def _sheet(frames: List[np.ndarray], path: str, n: int):
    import cv2
    idx = np.unique(np.linspace(0, len(frames) - 1, n).round().astype(int))
    tiles = [frames[i] for i in idx]
    cols = 4
    rows = int(np.ceil(len(tiles) / cols))
    h, w = tiles[0].shape[:2]
    canvas = np.full((rows * (h + 14), cols * w, 3), 255, np.uint8)
    for k, (t, fi) in enumerate(zip(tiles, idx)):
        r, c = divmod(k, cols)
        canvas[r * (h + 14) + 14:r * (h + 14) + 14 + h, c * w:(c + 1) * w] = t
        cv2.putText(canvas, f"t={fi}", (c * w + 2, r * (h + 14) + 11), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 1)
    cv2.imwrite(path, canvas[..., ::-1])


def run_episode(job: Dict) -> Dict:
    seed = job["seed"]
    t0 = time.time()
    try:
        _setup()
    except Exception:
        return {"seed": seed, "infra_error": True, "error": traceback.format_exc()}
    env, policy, cfg = _W["env"], _W["policy"], _W["cfg"]
    try:
        obs, info = env.reset(seed=seed)
        if hasattr(policy, "bind_env"):
            policy.bind_env(env)
        policy.reset()
        prompt = obs.get("prompt", cfg.task)
        tr = [_snap(env)]
        frames = []
        keep = job.get("frames", False)
        if keep:
            frames.append(np.concatenate([obs["images"][c] for c in sorted(obs["images"])], 1))
        steps, success, done = 0, False, False
        while not done:
            obs["prompt"] = obs.get("prompt", prompt)
            seq = np.asarray(policy.get_action(obs), np.float32).reshape(-1, 12)
            for a in seq:
                obs, _, term, trunc, info = env.step(a)
                steps += 1
                success = success or bool(info.get("success", False))
                tr.append(_snap(env))
                if keep:
                    frames.append(np.concatenate([obs["images"][c] for c in sorted(obs["images"])], 1))
                done = bool(term or trunc)
                if done:
                    break
        d = _classify(tr, success)
        d.update(seed=seed, success=success, steps=steps, time=time.time() - t0)
        if keep:
            d["_frames"] = frames
        return d
    except Exception:
        return {"seed": seed, "error": traceback.format_exc()}


def main(cfg: Cfg):
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if cfg.policy == "learned":
        from learn.train import load_checkpoint
        mc = load_checkpoint(cfg.ckpt)["model_cfg"]
        env_kw = {"image_size": tuple(mc["image_size"]), "cameras": tuple(mc["cameras"])}
    else:
        env_kw = {"image_size": (96, 128), "cameras": ("front", "right_wrist")}
    seeds = list(range(cfg.seed_start, cfg.seed_start + cfg.num_episodes))
    assert all(s < 100000 or s >= 100200 for s in seeds), "diagnostics must never touch test or confirmatory seeds"
    # keep frames for every episode only if contact sheets are wanted (cheap at 96x128)
    jobs = [{"seed": s, "frames": cfg.num_sheets > 0} for s in seeds]
    pool = mp.get_context("spawn").Pool(max(1, min(cfg.num_workers, 6, len(jobs))), initializer=_init,
                                        initargs=(dataclasses.asdict(cfg), env_kw))
    res, n_sheets = [], 0
    try:
        for r in pool.imap_unordered(run_episode, jobs):
            if "error" in r:
                print(f"[diag] seed {r['seed']} ERROR {r['error'][-300:]}", flush=True)
                res.append(r)
                continue
            fr = r.pop("_frames", None)
            if fr is not None and not r["success"] and n_sheets < cfg.num_sheets:
                p = OUT_DIR / f"{cfg.tag}_seed{r['seed']}_{r['mode']}.png"
                _sheet(fr, str(p), cfg.sheet_frames)
                n_sheets += 1
            res.append(r)
    finally:
        pool.close()
        pool.join()
    # re-run infra errors once in-process
    redo = [r["seed"] for r in res if r.get("infra_error")]
    if redo:
        _init(dataclasses.asdict(cfg), env_kw)
        res = [r for r in res if not r.get("infra_error")] + [run_episode({"seed": s}) for s in redo]
    res.sort(key=lambda r: r["seed"])
    ok = [r for r in res if "error" not in r]
    modes: Dict[str, int] = {}
    for r in ok:
        modes[r["mode"]] = modes.get(r["mode"], 0) + 1
    succ = [r for r in ok if r["success"]]
    summ = {"ckpt": cfg.ckpt, "condition": cfg.condition, "seeds": [seeds[0], seeds[-1]], "episodes": len(ok),
            "errors": len(res) - len(ok), "successes": len(succ),
            "success_rate": len(succ) / max(1, len(ok)),
            "avg_steps_success": float(np.mean([r["steps"] for r in succ])) if succ else None,
            "modes": dict(sorted(modes.items(), key=lambda kv: -kv[1])),
            "n_exec": cfg.n_exec, "temporal_ensemble": cfg.temporal_ensemble, "wall_s": time.time() - t0}
    fails = [r for r in ok if not r["success"]]
    if fails:
        summ["fail_stats"] = {
            "ever_grasp": int(sum(r["ever_grasp"] for r in fails)),
            "ever_on_green": int(sum(r["ever_on_green"] for r in fails)),
            "ever_inst_ok": int(sum(r["ever_inst_ok"] for r in fails)),
            "median_min_dxy_on_green_cm": float(np.median([r["min_dxy_on_green"] * 100 for r in fails
                                                           if r["min_dxy_on_green"] is not None]))
            if any(r["min_dxy_on_green"] is not None for r in fails) else None,
            "timeouts": int(sum(r["steps"] >= 400 for r in fails)),
        }
    out = {"summary": summ, "episodes": res, "config": dataclasses.asdict(cfg)}
    write_json(OUT_DIR / f"{cfg.tag}.json", out)
    print(json.dumps(summ, indent=1), flush=True)
    return summ


if __name__ == "__main__":
    import tyro
    main(tyro.cli(Cfg))
