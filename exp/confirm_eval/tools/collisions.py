"""Merge the per-episode arm-proximity side files of every SORT confirmatory cell into
results/confirm_sort_collisions.json (+ a markdown table on stdout), cross-checked episode by episode against the official
confirmatory records (success and step count must match). Collision-adjusted success = raw success AND the arms never
came closer than 1 cm (mesh-surface distance; this includes every interpenetration step).

  python exp/confirm_eval/tools/collisions.py [--write]
The output deliberately contains no SPEC-style records (no top-level method/seeds keys), so report builders ignore it.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

PROJ = "/home/qhhu/yushi/proj"
R = f"{PROJ}/results"
PX = f"{PROJ}/exp/confirm_eval/prox"
CONDS = ("nominal", "real_perturb", "hard_perturb")
METHODS = ("privileged_expert", "rule_based", "rule_based_front", "bc", "bc_dagger", "bc_dagger_seed1",
           "bc_dagger_seed2", "bc_dagger_explore")
SEEDS = list(range(100100, 100200))


def official(method, cond):
    """seed -> (success, steps or None) from the official confirmatory record; None if missing."""
    if method == "privileged_expert":
        p = f"{R}/confirm_teacher.json"
        if not os.path.exists(p):
            return None
        for r in json.load(open(p)):
            if r["task"] == "sort" and r["condition"] == cond:
                assert r["seeds"] == [100100, 100199]
                fail = set(r["failed_seeds"])
                return {s: (s not in fail, None) for s in SEEDS}, r
        return None
    if method.startswith("rule_based"):
        p = f"{R}/confirm_baseline_{method}_sort_{cond}.json"
        if not os.path.exists(p):
            return None
        r = json.load(open(p))
        assert r["seeds"] == [100100, 100199]
        return {e["seed"]: (bool(e["success"]), int(e["steps"])) for e in r["episodes_detail"]}, r
    p = f"{R}/confirm_sort.json"
    if not os.path.exists(p):
        return None
    for r in json.load(open(p)):
        if r["method"] == method and r["task"] == "sort" and r["condition"] == cond:
            assert r["seeds"] == [100100, 100199]
            return {e["seed"]: (bool(e["success"]), int(e["steps"])) for e in r["per_episode"]}, r
    return None


def side_dir(method, cond):
    return f"{PX}/privileged_expert_sort/{cond}" if method == "privileged_expert" else f"{PX}/{method}_sort_{cond}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    cells, eps_out, problems = {}, {}, []
    for m in METHODS:
        for c in CONDS:
            off = official(m, c)
            sd = side_dir(m, c)
            files = sorted(glob.glob(f"{sd}/*.json"))
            if off is None or not files:
                continue
            off, rec = off
            side = {}
            for f in files:
                e = json.load(open(f))
                side[e["seed"]] = e
            key = f"{m}/{c}"
            miss = [s for s in SEEDS if s not in side]
            bad = []
            rows = []
            for s in SEEDS:
                if s not in side:
                    continue
                e = side[s]
                ok, n = off[s]
                if e["eval_success"] != ok or e["success_tracker"] != ok or e["steps_tracker"] != e["eval_steps"] or \
                        (n is not None and e["eval_steps"] != n):
                    bad.append(s)
                coll = e["n_steps_lt1cm"] > 0
                rows.append({"seed": s, "success": ok, "steps": e["eval_steps"], "min_dist_m": e["min_dist_m"],
                             "min_dist_is_lower_bound": e["min_dist_is_lower_bound"],
                             "n_steps_interpenetration": e["n_steps_interpenetration"],
                             "n_steps_lt3mm": e["n_steps_lt3mm"], "n_steps_lt1cm": e["n_steps_lt1cm"],
                             "n_steps_box_overlap": e["n_steps_box_overlap"], "min_box_m": e["min_box_m"],
                             "close_pairs": e["close_pairs"],
                             "collision_adjusted_success": bool(ok and not coll)})
            if miss or bad:
                problems.append({"cell": key, "missing_side_files": miss, "mismatch_seeds": bad})
            n_ep = len(rows)
            raw = sum(r["success"] for r in rows)
            adj = [r for r in rows if r["collision_adjusted_success"]]
            pen = [r for r in rows if r["n_steps_interpenetration"] > 0]
            lt1 = [r for r in rows if r["n_steps_lt1cm"] > 0]
            box = [r for r in rows if r["n_steps_box_overlap"] > 0]
            md = [r["min_dist_m"] for r in rows if r["min_dist_m"] is not None]
            cells[key] = {
                "method": m, "task": "sort", "condition": c, "episodes": n_ep,
                "official_successes": rec.get("successes"),
                "raw_successes": raw,
                "collision_adjusted_successes": len(adj),
                "interpenetration_only_adjusted_successes": sum(1 for r in rows if r["success"] and r["n_steps_interpenetration"] == 0),
                "avg_steps_success_raw": (sum(r["steps"] for r in rows if r["success"]) / raw) if raw else None,
                "avg_steps_success_adjusted": (sum(r["steps"] for r in adj) / len(adj)) if adj else None,
                "episodes_interpenetration": len(pen), "episodes_lt1cm": len(lt1), "episodes_box_overlap": len(box),
                "successes_removed_by_adjustment": [r["seed"] for r in rows if r["success"] and not r["collision_adjusted_success"]],
                "seeds_interpenetration": [r["seed"] for r in pen], "seeds_lt1cm": [r["seed"] for r in lt1],
                "min_dist_over_episodes_m": min(md) if md else None,
                "median_min_dist_m": sorted(md)[len(md) // 2] if md else None,
                "steps_interpenetration_total": sum(r["n_steps_interpenetration"] for r in rows),
                "steps_lt1cm_total": sum(r["n_steps_lt1cm"] for r in rows),
                "crosscheck_ok": not miss and not bad and n_ep == 100,
            }
            eps_out[key] = rows
    out = {
        "what": "Sort arm-arm proximity on the CONFIRMATORY seeds 100100-100199, logged evaluator-side during the single "
                "official confirmatory evaluation of every method (exp/confirm_eval). Robot-robot contacts are disabled "
                "in the sim; this measures how close the two arms came (true sim state after reset and every step).",
        "confirm_seed_range": [100100, 100199],
        "definitions": {
            "min_dist_m": "minimum over the episode of the arm-arm distance: mesh-surface distance (dense samples ~1 per "
                          "2 mm^2 + vertices of the decimated link meshes, KD-tree) whenever the convex-hull distance < 2 cm, "
                          "otherwise the convex-hull distance (a lower bound, flagged min_dist_is_lower_bound); hull capped at 0.15 m",
            "n_steps_interpenetration": "steps with mesh-surface distance < 1.5 mm (surfaces cross or touch at the "
                                        "sampling resolution; observed crossings give 0.00-0.5 mm)",
            "n_steps_lt1cm": "steps with mesh-surface distance < 1 cm (includes interpenetration steps)",
            "n_steps_box_overlap": "steps where the primitive collision boxes of the two arms overlap (would be a "
                                   "contact if robot-robot contacts were enabled)",
            "collision_adjusted_success": "raw success AND n_steps_lt1cm == 0 (interpenetration or < 1 cm = failure)",
            "interpenetration_only_adjusted_successes": "raw success AND n_steps_interpenetration == 0 (the round-1 "
                                                        "fairness audit's weaker adjustment, for comparison)",
            "tools": "exp/confirm_eval/tools/armprox.py (geometry adapted from exp/audit_fairness), prox_hooks.py",
        },
        "generated_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
        "problems": problems,
        "cells": cells,
        "episodes_by_cell": eps_out,
    }
    print("| method | condition | raw k/100 | collision-adjusted k/100 | interpen.-only adjusted | eps interpen. | eps < 1 cm | "
          "eps box overlap | min dist (cm) | removed seeds | crosscheck |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for key, cs in cells.items():
        md = cs["min_dist_over_episodes_m"]
        print(f"| {cs['method']} | {cs['condition']} | {cs['raw_successes']} | {cs['collision_adjusted_successes']} | "
              f"{cs['interpenetration_only_adjusted_successes']} | "
              f"{cs['episodes_interpenetration']} | {cs['episodes_lt1cm']} | {cs['episodes_box_overlap']} | "
              f"{'-' if md is None else f'{100 * md:.2f}'} | {cs['successes_removed_by_adjustment']} | "
              f"{'ok' if cs['crosscheck_ok'] else 'PROBLEM'} |")
    if problems:
        print("PROBLEMS:", json.dumps(problems), file=sys.stderr)
    if a.write:
        p = f"{R}/confirm_sort_collisions.json"
        tmp = p + ".tmp"
        with open(tmp, "w") as f:
            json.dump(out, f, indent=1)
        os.replace(tmp, p)
        print(f"-> {p}")


if __name__ == "__main__":
    main()
