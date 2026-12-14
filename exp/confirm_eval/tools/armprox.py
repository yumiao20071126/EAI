"""EVALUATOR-SIDE arm-arm proximity logging for sort episodes (confirm_eval).

Geometry code adapted from the fairness auditor's tools (exp/audit_fairness/audit_rollout.py: ArmClearance,
exp/audit_fairness/refine_clearance.py: SurfaceClearance). Robot-robot contacts are disabled in the sim, so the arms can
pass through each other; this measures how close they come, from the TRUE simulator state after every control step
(and after reset). It never touches the env's own MjData (separate MjData copy), never changes the RNG state of the env
or the policy, and the policy never sees anything from it.

Per step:
  hull  = min signed distance between the convex hulls of all left-arm and right-arm geoms (link meshes + primitive
          pad/palm/housing/wrist boxes), via mj_geomDistance, capped at HULL_MAX. Lower bound of the true distance.
  box   = same, primitive collision boxes only (the sim's collision geometry; < 0 = certain overlap).
  surf  = when hull < REFINE: min distance between dense surface samples (~1 per 2 mm^2 + all vertices) of the actual
          (non-convex) link meshes (KD-tree). Crossing surfaces give ~0.0-0.5 mm.
  dist  = surf if computed else hull (lower bound; >= REFINE whenever surf was not computed).
Per episode: min_dist_m (= min over steps of dist; exact below REFINE, else a lower bound), min_hull_m, min_box_m,
  min_surface_m, steps with dist < 1 cm, < 3 mm, < 1.5 mm ("interpenetration": surfaces cross or touch at the sampling
  resolution), steps with primitive-box overlap (box < 0), closest link pairs.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np

HULL_MAX = 0.15
REFINE = 0.02
SPACING_MM2 = 2.0


class ArmClearance:
    def __init__(self, model, distmax=HULL_MAX):
        import mujoco
        self.mj, self.m, self.distmax = mujoco, model, float(distmax)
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
        best, best_prim, arg = self.distmax, self.distmax, None
        for k in np.nonzero(cd < self.distmax)[0]:
            dist = mj.mj_geomDistance(self.m, self.d, int(a[k]), int(b[k]), self.distmax, None)
            if dist < best:
                best, arg = dist, k
            if self.prim[k] and dist < best_prim:
                best_prim = dist
        pair = None if arg is None else (self.bn(int(a[arg])), self.bn(int(b[arg])))
        return float(best), float(best_prim), pair


class SurfaceClearance:
    def __init__(self, model, seed=0):
        import mujoco
        from scipy.spatial import cKDTree
        self.mj, self.m, self.KD = mujoco, model, cKDTree
        self.d = mujoco.MjData(model)
        bn = lambda g: mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[g]) or ""
        self.bn = bn
        rng = np.random.default_rng(seed)  # local generator: never touches global RNG state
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

    def __call__(self, qpos, thresh=REFINE):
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


class ProxTracker:
    """Attach to an SO101Env instance: wraps env.reset / env.step (instance attributes) and logs proximity."""

    def __init__(self, env):
        u = env.unwrapped
        self.env, self.u, self.model = env, u, u.model
        self.clr = ArmClearance(u.model)
        self.surf = None
        self._orig_reset, self._orig_step = env.reset, env.step
        env.reset = self._reset
        env.step = self._step
        self.ep = None
        self.done_eps = []

    # --- hooks (return exactly what the env returned)
    def _reset(self, *args, **kw):
        out = self._orig_reset(*args, **kw)
        if self.ep is not None:
            self.done_eps.append(self.finish())
        self.ep = {"seed": int(self.u._seed), "steps": 0, "success": False, "t0": time.time(),
                   "min_hull": np.inf, "min_box": np.inf, "min_surface": np.inf, "min_dist": np.inf,
                   "n_lt1cm": 0, "n_lt3mm": 0, "n_lt1p5mm": 0, "n_box_overlap": 0, "n_hull_overlap": 0,
                   "n_surf_evals": 0, "pairs": {}, "first_lt1cm_step": None}
        self._log()
        return out

    def _step(self, action):
        out = self._orig_step(action)
        if self.ep is not None:
            self.ep["steps"] += 1
            info = out[4]
            self.ep["success"] = self.ep["success"] or bool(info.get("success", False))
            self._log()
        return out

    def _log(self):
        e = self.ep
        q = np.array(self.u.data.qpos, dtype=np.float64, copy=True)
        h, bx, pair = self.clr(q)
        e["min_hull"] = min(e["min_hull"], h)
        e["min_box"] = min(e["min_box"], bx)
        if h < 0:
            e["n_hull_overlap"] += 1
        if bx < 0:
            e["n_box_overlap"] += 1
        dist = h
        if h < REFINE:
            if self.surf is None:
                self.surf = SurfaceClearance(self.model)
            s, spair = self.surf(q, thresh=REFINE)
            e["n_surf_evals"] += 1
            if np.isfinite(s):
                e["min_surface"] = min(e["min_surface"], s)
                dist = s
                if s < 0.01 and spair is not None:
                    k = f"{spair[0]}|{spair[1]}"
                    e["pairs"][k] = e["pairs"].get(k, 0) + 1
            else:
                dist = max(h, REFINE)  # no sample pair within REFINE -> true distance >= REFINE
        e["min_dist"] = min(e["min_dist"], dist)
        if dist < 0.01:
            e["n_lt1cm"] += 1
            if e["first_lt1cm_step"] is None:
                e["first_lt1cm_step"] = e["steps"]
        if dist < 0.003:
            e["n_lt3mm"] += 1
        if dist < 0.0015:
            e["n_lt1p5mm"] += 1

    def finish(self):
        e, self.ep = self.ep, None
        if e is None:
            return None
        f = lambda v: None if not np.isfinite(v) else round(float(v), 6)
        return {"seed": e["seed"], "success_tracker": bool(e["success"]), "steps_tracker": int(e["steps"]),
                "min_dist_m": f(e["min_dist"]), "min_dist_is_lower_bound": bool(e["min_dist"] >= REFINE),
                "min_hull_m": f(e["min_hull"]), "min_box_m": f(e["min_box"]), "min_surface_m": f(e["min_surface"]),
                "n_steps_lt1cm": e["n_lt1cm"], "n_steps_lt3mm": e["n_lt3mm"],
                "n_steps_interpenetration": e["n_lt1p5mm"], "n_steps_box_overlap": e["n_box_overlap"],
                "n_steps_hull_overlap": e["n_hull_overlap"], "n_surface_evals": e["n_surf_evals"],
                "first_lt1cm_step": e["first_lt1cm_step"], "close_pairs": e["pairs"],
                "prox_time_s": round(time.time() - e["t0"], 2)}


def write_side(out_dir, rec):
    """One JSON file per episode (written by the worker process that ran it)."""
    p = Path(out_dir)
    p.mkdir(parents=True, exist_ok=True)
    tmp = p / f".{rec['seed']}.json.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(rec, f)
    os.replace(tmp, p / f"{rec['seed']}.json")
