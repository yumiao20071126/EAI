"""Refined arm-arm clearance for flagged episodes (auditor's tool; analysis only).

The convex-hull distance used by audit_rollout.py is a LOWER bound on the true distance between the (non-convex)
link meshes (the gripper hull includes the open space between the jaws / around the camera mount). This script re-runs
given episodes with identical semantics and, on every step where the hull distance is < 1 cm, computes the distance
between dense surface samples of the actual link meshes (area-weighted samples, ~1 per 2 mm^2, plus all vertices) with
a KD-tree. Surfaces that cross (interpenetration) give a sample distance of ~1-2 mm; 'surf < 1 cm' therefore counts
real near-collisions and penetrations of the robot geometry (decimated visual meshes).

  python exp/audit_fairness/refine_clearance.py --method rule_based --task sort --condition nominal \
      --seed-list 100012,100008 --tag refine_sort_rule_based_nominal
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_rollout as AR  # noqa: E402  (same episode semantics, same policies/env construction)

SPACING_MM2 = 2.0


class SurfaceClearance:
    def __init__(self, model, seed=0):
        import mujoco
        from scipy.spatial import cKDTree
        self.mj, self.m, self.KD = mujoco, model, cKDTree
        self.d = mujoco.MjData(model)
        bn = lambda g: mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[g]) or ""
        self.bn = bn
        rng = np.random.default_rng(seed)
        self.samples = {}
        for g in range(model.ngeom):
            if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or not bn(g).split("/")[0] in ("left", "right"):
                continue
            mid = model.geom_dataid[g]
            va, vn = model.mesh_vertadr[mid], model.mesh_vertnum[mid]
            fa, fn = model.mesh_faceadr[mid], model.mesh_facenum[mid]
            V, F = model.mesh_vert[va:va + vn].astype(np.float64), model.mesh_face[fa:fa + fn]
            A = 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
            n = int(A.sum() * 1e6 / SPACING_MM2)
            tri = rng.choice(len(F), size=n, p=A / A.sum())
            r1, r2 = rng.random(n), rng.random(n)
            s = np.sqrt(r1)
            P = (1 - s)[:, None] * V[F[tri, 0]] + (s * (1 - r2))[:, None] * V[F[tri, 1]] + (s * r2)[:, None] * V[F[tri, 2]]
            self.samples[g] = np.concatenate([V, P], 0)
        self.L = [g for g in self.samples if bn(g).startswith("left/")]
        self.R = [g for g in self.samples if bn(g).startswith("right/")]

    def __call__(self, qpos, thresh=0.01):
        mj = self.mj
        self.d.qpos[:] = qpos
        mj.mj_kinematics(self.m, self.d)
        xp, xm = self.d.geom_xpos, self.d.geom_xmat.reshape(-1, 3, 3)
        rb = self.m.geom_rbound
        best, pair = np.inf, None
        trees = {}
        for a in self.L:
            for b in self.R:
                if np.linalg.norm(xp[a] - xp[b]) - rb[a] - rb[b] > thresh:
                    continue
                if mj.mj_geomDistance(self.m, self.d, a, b, thresh, None) >= thresh:
                    continue  # hull distance is a lower bound: >= thresh -> true distance >= thresh
                if b not in trees:
                    trees[b] = self.KD(self.samples[b] @ xm[b].T + xp[b])
                pa = self.samples[a] @ xm[a].T + xp[a]
                dd, _ = trees[b].query(pa, k=1, distance_upper_bound=thresh)
                dmin = float(np.min(dd))
                if dmin < best:
                    best, pair = dmin, (self.bn(a), self.bn(b))
        return best, pair


_W = {}


def _init(args):
    AR._init(args)


def run(seed):
    t0 = time.time()
    try:
        AR._setup()
        W = AR._W
        env, pol = W["env"], W["pol"]
        if "surf" not in _W:
            _W["surf"] = SurfaceClearance(env.unwrapped.model)
        surf, clr = _W["surf"], W["clr"]
        u = env.unwrapped
        obs, info = env.reset(seed=seed)
        if hasattr(pol, "bind_env"):
            pol.bind_env(env)
        pol.reset()
        steps, success, done = 0, False, False
        hull_min, surf_min, n_hull1, n_s1, n_s3, n_s0, pairs = 1.0, np.inf, 0, 0, 0, 0, {}

        def log():
            nonlocal hull_min, surf_min, n_hull1, n_s1, n_s3, n_s0
            h, _, _ = clr(u.data.qpos)
            hull_min = min(hull_min, h)
            if h < 0.01:
                n_hull1 += 1
                s, pr = surf(u.data.qpos)
                surf_min = min(surf_min, s)
                if s < 0.01:
                    n_s1 += 1
                    pairs[f"{pr[0]}|{pr[1]}"] = pairs.get(f"{pr[0]}|{pr[1]}", 0) + 1
                if s < 0.003:
                    n_s3 += 1
                if s < 0.0015:
                    n_s0 += 1

        log()
        while not done:
            seq = np.asarray(pol.get_action(obs), np.float32).reshape(-1, 12)
            for act in seq:
                obs, _, term, trunc, info = env.step(act)
                steps += 1
                success = success or bool(info.get("success", False))
                log()
                done = bool(term or trunc)
                if done:
                    break
        return {"seed": seed, "success": success, "steps": steps, "min_hull": hull_min,
                "min_surface": (None if not np.isfinite(surf_min) else surf_min), "n_hull_lt1cm": n_hull1,
                "n_surf_lt1cm": n_s1, "n_surf_lt3mm": n_s3, "n_surf_lt1p5mm": n_s0, "surf_pairs": pairs,
                "time": time.time() - t0}
    except Exception:
        return {"seed": seed, "error": traceback.format_exc()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--n-exec", type=int, default=None)
    ap.add_argument("--task", required=True)
    ap.add_argument("--condition", required=True)
    ap.add_argument("--seed-list", required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    seeds = [int(s) for s in a.seed_list.split(",") if s]
    args = dict(method=a.method, ckpt=a.ckpt, n_exec=a.n_exec, task=a.task, condition=a.condition, max_steps=None,
                sheets=[], sheet_every=20, tag=a.tag)
    t0 = time.time()
    with mp.get_context("spawn").Pool(max(1, min(a.workers, 6, len(seeds))), initializer=_init, initargs=(args,)) as p:
        res = sorted(p.map(run, seeds, chunksize=1), key=lambda r: r["seed"])
    for r in res:
        if "error" in r:
            print(r["seed"], r["error"][-800:])
    out = AR.OUT / f"{a.tag}.json"
    json.dump({"args": args, "episodes": res, "wall_s": time.time() - t0}, open(out, "w"), indent=1)
    for r in res:
        if "error" not in r:
            print(f"{a.tag} seed {r['seed']} succ {r['success']} steps {r['steps']} hull_min {r['min_hull']:.4f} "
                  f"surf_min {r['min_surface']} steps hull<1cm {r['n_hull_lt1cm']} surf<1cm {r['n_surf_lt1cm']} "
                  f"surf<3mm {r['n_surf_lt3mm']} pairs {r['surf_pairs']}", flush=True)


if __name__ == "__main__":
    main()
