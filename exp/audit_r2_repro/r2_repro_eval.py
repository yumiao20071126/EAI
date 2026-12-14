"""Round-2 reproduction auditor: independent episode loop (does NOT use learn.evaluate or baseline/eval_baseline.py and
never reads any results file).

For each seed: build so101sim env exactly as the recorded evaluators do (student: checkpoint image size + cameras;
baseline: 480x640 with the task's cameras), env.reset(seed), policy.reset(), then pass ONLY `obs` to the policy,
execute every returned action, stop on terminated/truncated. info / priv are read only by this evaluator, after each
step, for an independent end-state success re-check (never given to the policy).

Usage (from /home/qhhu/yushi/proj, MUJOCO_GL=egl):
  python exp/audit_r2_repro/r2_repro_eval.py --kind student --ckpt <ckpt> --n-exec 2 --task lift --condition nominal \
      --seeds 100100:100130 --workers 6 --out exp/audit_r2_repro/cells/<name>.json --label bc_dagger_v2_repro
  python exp/audit_r2_repro/r2_repro_eval.py --kind rule_based|rule_based_front --task ... (same)
"""
from __future__ import annotations

import os

# thread / GL settings BEFORE numpy / torch / cv2 are imported (inherited by spawned workers)
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402

import numpy as np  # noqa: E402

PROJ = "/home/qhhu/yushi/proj"
BASELINE_DIR = os.path.join(PROJ, "baseline")
FROZEN_JSON = None  # filled from baseline/FROZEN_PARAMS.txt line 7 (full Params dict frozen at 16:13)

# rule-based method overrides (same meaning as the baseline's own definitions: front-only = no wrist camera use)
METHOD_OVERRIDES = {"rule_based": {}, "rule_based_front": {"use_wrist": False, "wrist_place_refine": False}}
STABLE_N = {"lift": 1, "stack": 10, "sort": 3}

_G: dict = {}


def _frozen_params():
    with open(os.path.join(BASELINE_DIR, "FROZEN_PARAMS.txt")) as f:
        for line in f:
            line = line.strip()
            if line.startswith("{"):
                return json.loads(line)
    raise RuntimeError("no params line in FROZEN_PARAMS.txt")


def _init(cfg: dict):
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(cfg["egl_device"])
    if PROJ not in sys.path:
        sys.path.insert(0, PROJ)
    import cv2
    cv2.setNumThreads(1)
    _G.clear()
    _G["cfg"] = cfg


def _setup():
    if "env" in _G:
        return
    cfg = _G["cfg"]
    import so101sim
    P = so101sim.PerturbConfig
    pert = {"nominal": P.none, "real_perturb": P.real, "hard_perturb": getattr(P, "hard", None)}[cfg["condition"]]()
    task = cfg["task"]
    if cfg["kind"] == "student":
        import torch
        torch.set_num_threads(cfg["threads"])
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
        from learn.policy import LearnedPolicy
        pol = LearnedPolicy(cfg["ckpt"], device=cfg["device"], n_exec=cfg["n_exec"], num_threads=cfg["threads"],
                            task=task)
        assert torch.get_num_threads() == cfg["threads"]
        env = so101sim.make_env(task, image_size=tuple(pol.image_size), cameras=tuple(pol.cameras), perturb=pert,
                                max_steps=None)
        _G["pol_info"] = dict(n_exec=pol.n_exec, K=pol.K, temporal_ensemble=pol.temporal_ensemble,
                              cameras=list(pol.cameras), image_size=list(pol.image_size),
                              torch_threads=torch.get_num_threads())
    else:
        sys.path.insert(0, BASELINE_DIR)
        import dataclasses
        from calib import calibration_from_layout
        from policy import Params, VisualIKPolicy
        frozen = _frozen_params()
        params = Params(**METHOD_OVERRIDES[cfg["kind"]])
        full = dataclasses.asdict(params)
        # the defaults must equal the frozen parameter set (apart from the method override)
        exp = dict(frozen)
        exp.update(METHOD_OVERRIDES[cfg["kind"]])
        norm = {k: (list(v) if isinstance(v, tuple) else v) for k, v in full.items()}
        assert norm == exp, ("Params differ from FROZEN_PARAMS", norm, exp)
        pol = VisualIKPolicy(task, calibration_from_layout(), params)
        cams = ("front", "left_wrist", "right_wrist") if task == "sort" else ("front", "right_wrist")
        env = so101sim.make_env(task, image_size=None, cameras=cams, perturb=pert)
        _G["pol_info"] = dict(params=norm)
    _G["env"], _G["pol"] = env, pol


def _indep_ok(task, pv):
    """Evaluator-side end-state check from the privileged state (same criteria as the task definition)."""
    from so101sim import layout as L
    if task == "lift":
        return bool(pv["red_bottom_z"] >= 0.05)

    def rest(c):
        return bool(pv[f"{c}_table_contact"] and abs(pv[f"{c}_pos"][2] - pv[f"{c}_half"]) < 0.004
                    and np.linalg.norm(pv[f"{c}_linvel"]) < 0.05)

    def released(c):
        return not (pv[f"left_touch_{c}"] or pv[f"right_touch_{c}"])

    pr, pg = np.asarray(pv["red_pos"]), np.asarray(pv["green_pos"])
    if task == "stack":
        dxy = np.linalg.norm(pr[:2] - pg[:2])
        dz = pr[2] - pg[2]
        hz = pv["red_half"] + pv["green_half"]
        return bool(dxy < 0.015 and abs(dz - hz) < 0.004 and pv["cubes_touch"] and released("red") and rest("green")
                    and np.linalg.norm(pv["red_linvel"]) < 0.05)
    return bool(L.in_box(pr, "right") and L.in_box(pg, "left") and rest("red") and rest("green")
                and released("red") and released("green"))


def _sha_obs(obs):
    h = hashlib.sha1()
    for k in sorted(obs["images"]):
        h.update(np.ascontiguousarray(obs["images"][k]).tobytes())
    for k in sorted(obs["state"]):
        h.update(np.asarray(obs["state"][k], np.float32).tobytes())
    return h.hexdigest()[:16]


def run_seed(seed: int) -> dict:
    t0 = time.time()
    try:
        _setup()
        cfg, env, pol = _G["cfg"], _G["env"], _G["pol"]
        task = cfg["task"]
        obs, info = env.reset(seed=int(seed))
        pol.reset()
        obs0 = _sha_obs(obs)
        h = hashlib.sha1()
        steps = queries = 0
        succ_any = succ_final = False
        stable = 0
        indep = False
        done = False
        while not done:
            acts = np.asarray(pol.get_action(obs), np.float32).reshape(-1, 12)   # ONLY obs reaches the policy
            queries += 1
            for a in acts:
                h.update(a.tobytes())
                obs, _r, term, trunc, info = env.step(a)
                steps += 1
                succ_any = succ_any or bool(info["success"])
                ok = _indep_ok(task, info["priv"])
                stable = stable + 1 if ok else 0
                indep = indep or stable >= STABLE_N[task]
                if term or trunc:
                    succ_final = bool(info["success"])
                    done = True
                    break
        return dict(seed=int(seed), success=bool(succ_any), success_final=succ_final, indep_success=bool(indep),
                    steps=steps, queries=queries, act_sha1=h.hexdigest()[:16], obs0_sha1=obs0,
                    wall=round(time.time() - t0, 2), pid=os.getpid())
    except Exception:
        return dict(seed=int(seed), success=False, steps=-1, error=traceback.format_exc(), wall=time.time() - t0)


def _pol_info(_):
    _setup()
    return _G.get("pol_info")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=["student", "rule_based", "rule_based_front"])
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--n-exec", type=int, default=None)
    ap.add_argument("--task", required=True, choices=["lift", "stack", "sort"])
    ap.add_argument("--condition", required=True, choices=["nominal", "real_perturb", "hard_perturb"])
    ap.add_argument("--seeds", default="100100:100130")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--egl-device", default="0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", required=True)
    a = ap.parse_args()
    assert a.workers <= 6
    lo, hi = [int(x) for x in a.seeds.split(":")]
    seeds = list(range(lo, hi))
    cfg = dict(kind=a.kind, ckpt=a.ckpt, n_exec=a.n_exec, task=a.task, condition=a.condition, device=a.device,
               threads=a.threads, egl_device=a.egl_device)
    t0 = time.time()
    print(f"[repro] {a.label} {a.kind} {a.ckpt or ''} {a.task}/{a.condition} seeds {lo}..{hi - 1} workers {a.workers} "
          f"device {a.device} threads {a.threads}", flush=True)
    ctx = mp.get_context("spawn")
    with ctx.Pool(a.workers, initializer=_init, initargs=(cfg,)) as pool:
        eps = []
        for r in pool.imap_unordered(run_seed, seeds):
            eps.append(r)
            if "error" in r:
                print(f"[repro] seed {r['seed']} ERROR\n{r['error']}", flush=True)
        info = pool.apply(_pol_info, (0,))
    eps.sort(key=lambda r: r["seed"])
    succ = [e for e in eps if e["success"]]
    rec = dict(label=a.label, kind=a.kind, ckpt=a.ckpt, task=a.task, condition=a.condition, seeds=[lo, hi - 1],
               episodes=len(eps), successes=len(succ), success_rate=len(succ) / max(1, len(eps)),
               avg_steps_success=float(np.mean([e["steps"] for e in succ])) if succ else None,
               n_errors=sum("error" in e for e in eps), settings=dict(cfg, workers=a.workers), policy_info=info,
               wall_time_s=round(time.time() - t0, 1), started_utc=time.strftime("%H:%M:%S", time.gmtime(t0)),
               per_episode=eps)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(rec, f, indent=1)
    print(f"[repro] {a.label} {a.task}/{a.condition}: {len(succ)}/{len(eps)} errors {rec['n_errors']} "
          f"indep_mismatch {sum(e.get('indep_success') != e['success'] for e in eps)} "
          f"final_mismatch {sum(e.get('success_final') != e['success'] for e in eps)} wall {rec['wall_time_s']}s -> {a.out}",
          flush=True)


if __name__ == "__main__":
    main()
