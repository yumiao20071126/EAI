"""Auditor's independent reproduction runner (exp/audit_repro).

Own episode loop: it does NOT call learn.evaluate or baseline/eval_baseline.py, and it never reads any cached
per-episode outcome.  It only imports the policy classes (learn.policy.LearnedPolicy, baseline VisualIKPolicy)
and so101sim.make_env, i.e. the objects whose behaviour is being audited.

Per episode it records: env success flag, steps, terminated/truncated, number of policy queries, an INDEPENDENT
success re-check from the privileged end state (evaluator side only), a sha1 of the executed action sequence and
of the first observation (determinism fingerprints) and, optionally (--shadow-device), the max |difference| between
the executed chunk and the same network evaluated on another device (CPU vs GPU numeric drift, not executed).

Output: one JSON per cell at --out (never written into proj/results/ by this script).

  MUJOCO_GL=egl python exp/audit_repro/repro_eval.py --method student --ckpt exp/exp_lift/main/ckpt/iter6/ckpt_last.pt \
      --n-exec 1 --task lift --condition nominal --seeds 100000:100030 --workers 6 --out exp/audit_repro/cells/x.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import subprocess
import sys
import time
import traceback

PROJ = "/home/qhhu/yushi/proj"


def _gpu_free():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        return {int(a): int(b) for a, b in (l.split(",") for l in out.strip().splitlines())}
    except Exception:
        return {}


def _setup_process(threads: int):
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    if "MUJOCO_EGL_DEVICE_ID" not in os.environ:
        free = _gpu_free()
        if free:
            os.environ["MUJOCO_EGL_DEVICE_ID"] = str(max(free, key=lambda i: free[i]))
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[k] = str(threads)
    if PROJ not in sys.path:
        sys.path.insert(0, PROJ)
    import torch
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except Exception:
        pass
    try:
        import cv2
        cv2.setNumThreads(1)
    except Exception:
        pass


CFG: dict = {}
W: dict = {}


def _init(cfg):
    CFG.clear()
    CFG.update(cfg)
    _setup_process(cfg["threads"])


def _make_perturb(cond):
    from so101sim import PerturbConfig
    return {"nominal": PerturbConfig.none, "real_perturb": PerturbConfig.real, "hard_perturb": PerturbConfig.hard}[cond]()


def _make_env(**kw):
    from so101sim import make_env
    last = None
    for i in range(8):
        try:
            return make_env(**kw)
        except Exception as e:  # EGL context creation fails transiently when a GPU is full
            last = e
            time.sleep(5 + 5 * i)
    raise RuntimeError(f"make_env failed: {last}")


def _lazy():
    if "env" in W:
        return
    c = CFG
    task = c["task"]
    if c["method"] == "student":
        import torch  # noqa: F401
        from learn.policy import LearnedPolicy
        from learn.train import load_checkpoint
        mc = load_checkpoint(c["ckpt"])["model_cfg"]
        W["env"] = _make_env(task=task, image_size=tuple(mc["image_size"]), cameras=tuple(mc["cameras"]),
                             perturb=_make_perturb(c["condition"]), max_steps=None)
        W["policy"] = LearnedPolicy(c["ckpt"], device=c["device"], n_exec=c["n_exec"], num_threads=c["threads"],
                                    task=task)
        if c.get("shadow_device"):
            W["shadow"] = LearnedPolicy(c["ckpt"], device=c["shadow_device"], n_exec=c["n_exec"],
                                        num_threads=c["threads"], task=task)
    else:
        sys.path.insert(0, os.path.join(PROJ, "baseline"))
        from calib import calibration_from_layout
        from policy import Params, VisualIKPolicy
        overrides = {"rule_based": {}, "rule_based_front": {"use_wrist": False, "wrist_place_refine": False}}[c["method"]]
        cams = ("front", "left_wrist", "right_wrist") if task == "sort" else ("front", "right_wrist")
        W["env"] = _make_env(task=task, image_size=None, cameras=cams, perturb=_make_perturb(c["condition"]),
                             max_steps=None)
        W["policy"] = VisualIKPolicy(task, calibration_from_layout(), Params(**overrides))


def _indep_success(task, pv):
    """Evaluator-side re-check of the task goal from the privileged end state (looser than the env's check: no
    stability-duration requirement), used only to catch a harness that mis-records success."""
    import numpy as np
    from so101sim import layout as L
    if task == "lift":
        return bool(pv["red_bottom_z"] >= 0.05 - 1e-6)
    robot_touch = lambda c: bool(pv.get(f"left_touch_{c}", False) or pv.get(f"right_touch_{c}", False))
    if task == "stack":
        pr, pg = np.asarray(pv["red_pos"]), np.asarray(pv["green_pos"])
        hz = float(pv["red_half"]) + float(pv["green_half"])
        return bool(np.linalg.norm(pr[:2] - pg[:2]) < 0.015 and abs((pr[2] - pg[2]) - hz) < 0.004
                    and not robot_touch("red"))
    if task == "sort":
        pr, pg = np.asarray(pv["red_pos"]), np.asarray(pv["green_pos"])
        return bool(L.in_box(pr, "right") and L.in_box(pg, "left") and abs(pr[2] - float(pv["red_half"])) < 0.004
                    and abs(pg[2] - float(pv["green_half"])) < 0.004 and not robot_touch("red")
                    and not robot_touch("green"))
    raise ValueError(task)


def run_episode(seed: int) -> dict:
    import numpy as np
    t0 = time.time()
    try:
        _lazy()
    except Exception:
        return {"seed": seed, "error": traceback.format_exc(), "infra_error": True}
    env, pol, task = W["env"], W["policy"], CFG["task"]
    shadow = W.get("shadow")
    try:
        obs, info = env.reset(seed=seed)
        pol.reset()
        if shadow is not None:
            shadow.reset()
        h_obs = hashlib.sha1()
        for k in sorted(obs["images"]):
            h_obs.update(np.ascontiguousarray(obs["images"][k]).tobytes())
        h_obs.update(np.concatenate([obs["state"]["left_arm"], obs["state"]["right_arm"]]).astype(np.float32).tobytes())
        h_act = hashlib.sha1()
        steps, queries, done, success_any = 0, 0, False, False
        term = trunc = False
        shadow_max, shadow_sum, shadow_n, shadow_first_max = 0.0, 0.0, 0, None
        while not done:
            seq = np.asarray(pol.get_action(obs), np.float32).reshape(-1, 12)
            if shadow is not None:
                other = np.asarray(shadow.predict_chunk(obs), np.float32)[: seq.shape[0]]
                d = float(np.max(np.abs(other - seq)))
                shadow_max = max(shadow_max, d)
                shadow_sum += d
                shadow_n += 1
                if shadow_first_max is None:
                    shadow_first_max = d
            queries += 1
            for a in seq:
                h_act.update(a.tobytes())
                obs, _, term, trunc, info = env.step(a)
                steps += 1
                success_any = success_any or bool(info["success"])
                if term or trunc:
                    done = True
                    break
        pv = info["priv"]
        out = {"seed": seed, "success": bool(success_any), "steps": steps, "terminated": bool(term),
               "truncated": bool(trunc), "queries": queries, "indep_success": _indep_success(task, pv),
               "final_success_flag": bool(info["success"]), "act_sha1": h_act.hexdigest()[:16],
               "obs0_sha1": h_obs.hexdigest()[:16], "time_s": round(time.time() - t0, 2),
               "egl_device": os.environ.get("MUJOCO_EGL_DEVICE_ID")}
        if shadow is not None:
            out["shadow_max_abs_rad"] = shadow_max
            out["shadow_mean_max_abs_rad"] = shadow_sum / max(1, shadow_n)
            out["shadow_first_query_max_abs_rad"] = shadow_first_max
        return out
    except Exception:
        return {"seed": seed, "error": traceback.format_exc()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=["student", "rule_based", "rule_based_front"])
    ap.add_argument("--task", required=True, choices=["lift", "stack", "sort"])
    ap.add_argument("--condition", required=True, choices=["nominal", "real_perturb", "hard_perturb"])
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--n-exec", type=int, default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--shadow-device", default=None)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--seeds", default="100000:100030")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="")
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    assert "/proj/results/" not in out, "this runner never writes into proj/results"
    lo, hi = (int(x) for x in a.seeds.split(":"))
    seeds = list(range(lo, hi))
    cfg = dict(method=a.method, task=a.task, condition=a.condition, ckpt=a.ckpt, n_exec=a.n_exec, device=a.device,
               shadow_device=a.shadow_device, threads=a.threads)
    nw = max(1, min(a.workers, 6, len(seeds)))
    t0 = time.time()
    print(f"[repro] {a.label} {cfg} seeds {lo}..{hi - 1} workers {nw}", flush=True)
    with mp.get_context("spawn").Pool(nw, initializer=_init, initargs=(cfg,)) as pool:
        res = list(pool.imap_unordered(run_episode, seeds))
    for rnd in range(2):  # infrastructure (EGL) errors only: re-run in-process
        redo = [r["seed"] for r in res if r.get("infra_error")]
        if not redo:
            break
        print(f"[repro] re-running {len(redo)} infra-error episodes", flush=True)
        _init(cfg)
        W.clear()
        res = [r for r in res if not r.get("infra_error")] + [run_episode(s) for s in redo]
    res.sort(key=lambda r: r["seed"])
    errs = [r for r in res if "error" in r]
    for r in errs:
        print(f"[repro] seed {r['seed']} ERROR\n{r['error']}", flush=True)
    ok = [r for r in res if r.get("success")]
    rec = {"label": a.label, "config": cfg, "seeds": [lo, hi - 1], "episodes": len(res), "successes": len(ok),
           "errors": len(errs), "avg_steps_success": (sum(r["steps"] for r in ok) / len(ok)) if ok else None,
           "wall_time_s": round(time.time() - t0, 1), "host_load": os.getloadavg(), "per_episode": res,
           "argv": sys.argv}
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out + ".tmp", "w") as f:
        json.dump(rec, f, indent=1)
    os.replace(out + ".tmp", out)
    print(f"[repro] {a.label} {a.method} {a.task}/{a.condition}: {len(ok)}/{len(res)} errors={len(errs)} "
          f"avg_steps={rec['avg_steps_success']} wall={rec['wall_time_s']}s -> {out}", flush=True)


if __name__ == "__main__":
    main()
