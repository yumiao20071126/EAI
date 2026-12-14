"""r2_sort summaries (read-only):
  python exp/r2_sort/scripts/summarize.py val       # per-iteration table from exp/r2_sort/seed*/dagger_log.json
  python exp/r2_sort/scripts/summarize.py confirm [--write]
      confirmatory table from results/r2_sort_confirm.json + arm-proximity side files exp/r2_sort/prox/<method>_sort_<cond>/
      (cross-checked per episode: success and steps must match the official record). Collision-adjusted success =
      success AND the arms never closer than 1 cm (mesh-surface distance; includes interpenetration) - same definition as
      exp/confirm_eval/tools/collisions.py. --write -> exp/r2_sort/confirm_sort_collisions_r2.json (no SPEC keys).
"""
import glob
import json
import os
import sys

PROJ = "/home/qhhu/yushi/proj"
R2 = f"{PROJ}/exp/r2_sort"
CONDS = ("nominal", "real_perturb", "hard_perturb")
METHODS = ("bc_v2", "bc_dagger_v2", "bc_dagger_v2_seed1")


def val():
    for run in ("seed0", "seed1"):
        p = f"{R2}/{run}/dagger_log.json"
        if not os.path.exists(p):
            continue
        print(f"\n### {run}")
        print("| iter | beta | collected (succ) | frames | train eps / frames | steps | train min | iter min | "
              "val nominal k/100 (steps) | val real k/100 (steps) |")
        print("|---|---|---|---|---|---|---|---|---|---|")
        for r in sorted(json.load(open(p)), key=lambda r: r["iter"]):
            c, t, v = r["collect"], r.get("train", {}), r["val"]

            def f(cond):
                x = v.get(cond)
                if not x:
                    return "-"
                st = x["avg_steps_success"]
                return f"{x['successes']}/{x['episodes']} ({st:.1f})" if st else f"{x['successes']}/{x['episodes']}"
            print(f"| {r['iter']} | {r['beta']:.3f} | {c['episodes']} ({c['successes']}) | {c['frames']} | "
                  f"{t.get('episodes', '-')} / {t.get('frames', '-')} | {t.get('steps', '-')} | "
                  f"{r['train_time_s'] / 60:.1f} | {r['iter_time_s'] / 60:.1f} | {f('nominal')} | {f('real_perturb')} |")


def confirm(write=False):
    p = f"{PROJ}/results/r2_sort_confirm.json"
    recs = json.load(open(p)) if os.path.exists(p) else []
    recs = recs if isinstance(recs, list) else [recs]
    out, rows_md = {}, []
    for m in METHODS:
        for c in CONDS:
            rr = [r for r in recs if r["method"] == m and r["condition"] == c and r["seeds"] == [100100, 100199]]
            if not rr:
                continue
            assert len(rr) == 1, f"duplicate confirmatory record {m} {c}"
            r = rr[0]
            off = {e["seed"]: (bool(e["success"]), int(e["steps"])) for e in r["per_episode"]}
            side = {}
            for f in glob.glob(f"{R2}/prox/{m}_sort_{c}/*.json"):
                e = json.load(open(f))
                side[e["seed"]] = e
            miss = [s for s in off if s not in side]
            bad = [s for s, (ok, n) in off.items() if s in side and (side[s]["eval_success"] != ok or
                                                                     side[s]["eval_steps"] != n)]
            adj = [s for s, (ok, n) in off.items() if ok and s in side and side[s]["n_steps_lt1cm"] == 0]
            pen = [s for s in side if side[s]["n_steps_interpenetration"] > 0]
            lt1 = [s for s in side if side[s]["n_steps_lt1cm"] > 0]
            md = [side[s]["min_dist_m"] for s in side if side[s]["min_dist_m"] is not None]
            errs = [e for e in r["per_episode"] if e["steps"] < 0]
            cell = {"method": m, "condition": c, "successes": r["successes"], "episodes": r["episodes"],
                    "avg_steps_success": r["avg_steps_success"], "collision_adjusted_successes": len(adj) if not miss else None,
                    "episodes_interpenetration": len(pen), "episodes_lt1cm": len(lt1),
                    "successes_removed": sorted(s for s in off if off[s][0] and s not in adj),
                    "min_dist_m": min(md) if md else None, "missing_side_files": miss, "mismatch": bad,
                    "errored_episodes": len(errs), "wall_time_s": r.get("wall_time_s"),
                    "ckpt": r["train_info"].get("ckpt")}
            out[f"{m}/{c}"] = cell
            st = r["avg_steps_success"]
            rows_md.append(f"| {m} | {c} | {r['successes']}/{r['episodes']} | {st:.1f} | "
                           f"{cell['collision_adjusted_successes']} | {len(pen)} | {len(lt1)} | "
                           f"{'-' if not md else f'{100 * min(md):.2f}'} | "
                           f"{'ok' if not miss and not bad and not errs else f'PROBLEM miss={len(miss)} bad={bad} err={len(errs)}'} |")
    print("| method | condition | k/100 | avg steps (succ) | collision-adjusted k/100 | eps interpen. | eps < 1 cm | "
          "min arm-arm dist (cm) | crosscheck |")
    print("|---|---|---|---|---|---|---|---|---|")
    print("\n".join(rows_md))
    if write:
        q = f"{R2}/confirm_sort_collisions_r2.json"
        json.dump({"what": "r2_sort confirmatory cells (seeds 100100-100199) with arm-proximity side files; "
                           "collision_adjusted = success AND n_steps_lt1cm == 0", "cells": out}, open(q, "w"), indent=1)
        print("->", q)


if __name__ == "__main__":
    if sys.argv[1] == "val":
        val()
    else:
        confirm("--write" in sys.argv)
