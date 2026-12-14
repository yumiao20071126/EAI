"""Label-flip metric, teacher v1 vs v2, on states VISITED BY ROUND-1 STUDENTS (val seeds; offline replay of the recorded
student actions with render=False, physics identical to the recorded rollouts).

At every `stride`-th state and for every active arm whose label comes from the grasp-seeking branch (the expert called
_choose_yaw), the expert (v1 and v2, same state) is queried at the unperturbed state and at perturbed copies of the
state where only the robot's OWN joints change (sim state restored exactly afterwards with mj_copyData):
  * wrist roll of that arm +-1 deg and +-2 deg (4 copies),
  * 2 random copies with U(-2,2) deg on pan / lift / elbow / wrist_flex of that arm.
Flip events (any of the perturbed copies vs. the unperturbed label):
  yaw      : chosen directed grasp yaw changes (|d| > 0.3 rad, i.e. another face option)
  roll     : commanded wrist-roll step reverses sign with |step| >= 0.05 rad on both sides (a restoring controller
             changes its step by <= ~0.035 rad for a 2 deg perturbation, so this is a discontinuity)
  dz       : commanded vertical motion of the grasp site reverses sign with |dz| >= 2 mm on both sides
  grip     : commanded gripper step reverses sign with |dg| >= 0.05 rad on both sides
  phase    : phase name changes
"Deadlock" states = states of FAILED student episodes in their last 200 steps.

  $PY exp/teacher_v2/scripts/flip_metric.py --rollouts exp/teacher_v2/rollouts/stack_iter6_real --stride 2 --procs 2 \
      --out exp/teacher_v2/flip_stack_real.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, "/home/qhhu/yushi/proj")
os.environ.setdefault("MUJOCO_GL", "egl")
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_k] = "1"

DEG = np.pi / 180
ROLL_DELTAS = (-2.0, -1.0, 1.0, 2.0)
N_RAND = 2
EVENTS = ("yaw", "roll", "dz", "grip", "phase")


def _wrap_expert(ex):
    orig = ex._choose_yaw

    def rec(side, priv, c, q6, tilt_g=0.0):
        y, e = orig(side, priv, c, q6, tilt_g)
        ex._rec[side] = float(y)
        return y, e

    ex._rec = {}
    ex._choose_yaw = rec
    return ex


def _label(ex, env, side):
    ex._rec = {}
    a = np.asarray(ex.act(env), float)
    p = env.unwrapped.priv_state()
    o = 0 if side == "left" else 6
    q = p["q_true"][o:o + 6]
    tgt = a[o:o + 6] - p["joint_offset"][o:o + 6]
    ik = ex.iks[side]
    z0 = ik.fk(q[:5].copy())[0][2]
    z1 = ik.fk(tgt[:5].copy())[0][2]
    return dict(yaw=ex._rec.get(side), roll=float(tgt[4] - q[4]), dz=float(z1 - z0), dg=float(tgt[5] - q[5]),
                phase=ex.phase.get(side))


def _flips(l0, lp):
    ev = dict.fromkeys(EVENTS, False)
    if l0["yaw"] is not None and lp["yaw"] is not None:
        ev["yaw"] = abs((lp["yaw"] - l0["yaw"] + np.pi) % (2 * np.pi) - np.pi) > 0.3
    ev["roll"] = np.sign(l0["roll"]) != np.sign(lp["roll"]) and abs(l0["roll"]) >= 0.05 and abs(lp["roll"]) >= 0.05
    ev["dz"] = np.sign(l0["dz"]) != np.sign(lp["dz"]) and abs(l0["dz"]) >= 0.002 and abs(lp["dz"]) >= 0.002
    ev["grip"] = np.sign(l0["dg"]) != np.sign(lp["dg"]) and abs(l0["dg"]) >= 0.05 and abs(lp["dg"]) >= 0.05
    ev["phase"] = l0["phase"] != lp["phase"]
    return ev


def _run(args):
    path, stride, variants = args
    import mujoco
    from so101sim import PerturbConfig, make_env, make_expert
    z = np.load(path, allow_pickle=True)
    task, cond, seed = str(z["task"]), str(z["condition"]), int(z["seed"])
    acts, success = z["actions"], bool(z["success"])
    pert = {"nominal": PerturbConfig.none(), "real_perturb": PerturbConfig.real()}[cond]
    env = make_env(task, render=False, perturb=pert)
    e = env.unwrapped
    exs = {v: _wrap_expert(make_expert(task) if v == "v1" else make_expert(task, variant=v)) for v in variants}
    env.reset(seed=seed)
    for ex in exs.values():
        ex.reset(env)
    backup = mujoco.MjData(e.model)
    sides = ("left", "right") if task == "sort" else ("right",)
    T = len(acts)
    rows = []
    info = {"success": False}
    for t in range(T):
        if t % stride == 0:
            rng = np.random.default_rng(seed * 100003 + t)
            perts = [("roll", np.r_[0, 0, 0, 0, d * DEG]) for d in ROLL_DELTAS]
            perts += [("joints", np.r_[rng.uniform(-2, 2, 4) * DEG, 0.0]) for _ in range(N_RAND)]
            for side in sides:
                l0 = {v: _label(ex, env, side) for v, ex in exs.items()}
                if all(l0[v]["yaw"] is None for v in exs):
                    continue  # not in the grasp-seeking branch for either teacher (holding / placed / waiting)
                ev = {v: dict.fromkeys(EVENTS, False) for v in exs}
                ev_roll = {v: dict.fromkeys(EVENTS, False) for v in exs}
                adr = next(iter(exs.values())).iks[side].qadr
                for kind, dq in perts:
                    mujoco.mj_copyData(backup, e.model, e.data)
                    e.data.qpos[adr] += dq
                    mujoco.mj_forward(e.model, e.data)
                    for v, ex in exs.items():
                        f = _flips(l0[v], _label(ex, env, side))
                        for k in EVENTS:
                            ev[v][k] |= f[k]
                            if kind == "roll":
                                ev_roll[v][k] |= f[k]
                    mujoco.mj_copyData(e.data, e.model, backup)
                rows.append(dict(t=t, side=side, deadlock=(not success) and t >= T - 200,
                                 l0={v: l0[v] for v in exs}, ev=ev, ev_roll=ev_roll))
        _, _, term, trunc, info = env.step(acts[t])
        if term or trunc:
            break
    return dict(path=path, task=task, cond=cond, seed=seed, success=success, replay_success=bool(info["success"]),
                steps=T, rows=rows)


def summarize(eps, variants=("v1", "v2")):
    out = {}
    for subset in ("all", "deadlock", "success_eps"):
        sel = []
        for ep in eps:
            for r in ep["rows"]:
                if subset == "deadlock" and not r["deadlock"]:
                    continue
                if subset == "success_eps" and not ep["success"]:
                    continue
                sel.append(r)
        d = {"n_states": len(sel)}
        for v in variants:
            for k in EVENTS:
                d[f"{v}_{k}"] = float(np.mean([r["ev"][v][k] for r in sel])) if sel else None
                d[f"{v}_{k}_rollonly"] = float(np.mean([r["ev_roll"][v][k] for r in sel])) if sel else None
            ph = {}
            for r in sel:
                ph[r["l0"][v]["phase"]] = ph.get(r["l0"][v]["phase"], 0) + 1
            d[f"{v}_phases"] = dict(sorted(ph.items(), key=lambda x: -x[1]))
        out[subset] = d
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", nargs="+", required=True)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--max-success-eps", type=int, default=1000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--variants", nargs="+", default=["v1", "v2"])
    a = ap.parse_args()
    paths = []
    for d in a.rollouts:
        ps = sorted(glob.glob(os.path.join(d, "ep_*.npz")))
        fails = [p for p in ps if not bool(np.load(p)["success"])]
        succ = [p for p in ps if bool(np.load(p)["success"])][: a.max_success_eps]
        paths += fails + succ
    t0 = time.time()
    with Pool(a.procs) as pool:
        eps = pool.map(_run, [(p, a.stride, tuple(a.variants)) for p in paths], chunksize=1)
    mism = [(ep["seed"], ep["success"], ep["replay_success"]) for ep in eps if ep["success"] != ep["replay_success"]]
    summ = summarize(eps, tuple(a.variants))
    res = {"rollouts": a.rollouts, "stride": a.stride, "episodes": len(eps), "replay_mismatches": mism,
           "summary": summ, "time_s": time.time() - t0,
           "deadlock_traces": {f"{ep['task']}_{ep['cond']}_{ep['seed']}": [
               dict(t=r["t"], side=r["side"], **{f"{v}_{k}": r["l0"][v][k] for v in a.variants
                                                 for k in ("phase", "roll", "dz", "dg", "yaw")},
                    **{f"{v}_flip": [k for k in EVENTS if r["ev"][v][k]] for v in a.variants})
               for r in ep["rows"] if r["deadlock"]] for ep in eps if not ep["success"]}}
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1, default=float)
    print(json.dumps({"episodes": len(eps), "replay_mismatches": mism, "time_s": round(time.time() - t0)}))
    for subset, d in summ.items():
        print(f"--- {subset}: n_states={d['n_states']}")
        for v in a.variants:
            print(f"  {v}: " + "  ".join(f"{k}={d[f'{v}_{k}']:.3f}" if d[f'{v}_{k}'] is not None else f"{k}=NA"
                                       for k in EVENTS) + "   | roll-only: " +
                  "  ".join(f"{k}={d[f'{v}_{k}_rollonly']:.3f}" if d[f'{v}_{k}_rollonly'] is not None else f"{k}=NA"
                            for k in ("yaw", "roll")))
            print(f"      phases: {d[f'{v}_phases']}")


if __name__ == "__main__":
    main()
