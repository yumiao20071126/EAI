"""Compare the auditor's fresh runs (exp/audit_repro/cells/*.json) episode-by-episode with the recorded test results.

Recorded sources (read only AFTER the fresh runs were written):
  student  : results/exp_{lift,stack,sort}_test.json, record method == "bc_dagger", field per_episode
  baselines: results/baseline_<method>_<task>_<condition>.json, field episodes_detail
Prints a markdown summary (results/audit_repro.json is written by build_json.py).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os

PROJ = "/home/qhhu/yushi/proj"
CELLS = f"{PROJ}/exp/audit_repro/cells"
TASKS = ("lift", "stack", "sort")
CONDS = ("nominal", "real_perturb")
STUDENT_FILE = {t: f"{PROJ}/results/exp_{t}_test.json" for t in TASKS}
CKPT = {"lift": "exp/exp_lift/main/ckpt/iter6/ckpt_last.pt", "stack": "exp/exp_stack/main/ckpt/iter6/ckpt_last.pt",
        "sort": "exp/exp_sort/cont/ckpt/iter7/ckpt_last.pt"}


def sha256(p):
    h = hashlib.sha256()
    with open(os.path.join(PROJ, p), "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def wilson(k, n, z=1.96):
    if n == 0:
        return (None, None)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(c - h, 3), round(c + h, 3))


def recorded(method, task, cond):
    if method == "bc_dagger":
        recs = [r for r in json.load(open(STUDENT_FILE[task])) if r["method"] == "bc_dagger" and r["condition"] == cond]
        assert len(recs) == 1, (task, cond, len(recs))
        r = recs[0]
        return {e["seed"]: (bool(e["success"]), int(e["steps"])) for e in r["per_episode"]}, r, STUDENT_FILE[task]
    f = f"{PROJ}/results/baseline_{method}_{task}_{cond}.json"
    r = json.load(open(f))
    return {e["seed"]: (bool(e["success"]), int(e["steps"])) for e in r["episodes_detail"]}, r, f


def compare_cell(fresh, rec_map):
    rows = fresh["per_episode"]
    same, steps_diff, flip_sf, flip_fs, missing, indep_mismatch = 0, 0, [], [], [], []
    step_deltas = []
    for e in rows:
        s = e["seed"]
        if "error" in e:
            missing.append(s)
            continue
        if e.get("indep_success") is not None and bool(e["indep_success"]) != bool(e["success"]):
            indep_mismatch.append(s)
        if s not in rec_map:
            missing.append(s)
            continue
        rs, rst = rec_map[s]
        if rs == e["success"] and rst == e["steps"]:
            same += 1
        elif rs == e["success"]:
            steps_diff += 1
            step_deltas.append(e["steps"] - rst)
        elif rs and not e["success"]:
            flip_sf.append(s)
        else:
            flip_fs.append(s)
    seeds = [e["seed"] for e in rows]
    rec_succ = sum(rec_map[s][0] for s in seeds if s in rec_map)
    return dict(n=len(rows), fresh_succ=sum(bool(e.get("success")) for e in rows), rec_succ=rec_succ,
                identical=same, same_outcome_diff_steps=steps_diff, step_deltas=step_deltas,
                flips_rec_success_to_fail=flip_sf, flips_rec_fail_to_success=flip_fs, missing_or_error=missing,
                indep_success_mismatch=indep_mismatch)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="cpu", help="comma list of student variants: cpu,cpu_rerun,gpu,cpu4t")
    ap.add_argument("--no-write", action="store_true")
    a = ap.parse_args()
    out_recs, lines = [], []
    lines.append("| method | task | condition | fresh k/30 | recorded k/30 (same seeds) | diff | identical (succ & steps) | "
                 "same outcome, diff steps | flips rec S->F | flips rec F->S | indep. success check mismatches |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    variants = a.variants.split(",")
    for method in ("bc_dagger", "rule_based", "rule_based_front"):
        for task in TASKS:
            for cond in CONDS:
                vlist = variants if method == "bc_dagger" else ["base"]
                for v in vlist:
                    if method == "bc_dagger":
                        fn = {"cpu": f"student_cpu_{task}_{cond}.json", "cpu_rerun": f"student_cpu_rerun_{task}_{cond}.json",
                              "gpu": f"student_gpu_{task}_{cond}.json", "cpu4t": f"student_cpu4t_{task}_{cond}.json"}[v]
                    else:
                        fn = f"{method}_{task}_{cond}.json"
                    path = os.path.join(CELLS, fn)
                    if not os.path.exists(path):
                        lines.append(f"| {method} ({v}) | {task} | {cond} | MISSING | | | | | | | |")
                        continue
                    fresh = json.load(open(path))
                    rec_map, rec, rec_file = recorded(method, task, cond)
                    c = compare_cell(fresh, rec_map)
                    tag = method if v in ("base", "cpu") else f"{method} [{v}]"
                    diff = c["fresh_succ"] - c["rec_succ"]
                    lines.append(f"| {tag} | {task} | {cond} | {c['fresh_succ']}/{c['n']} | {c['rec_succ']}/{c['n']} | "
                                 f"{diff:+d}{' **>2**' if abs(diff) > 2 else ''} | {c['identical']} | {c['same_outcome_diff_steps']}"
                                 f"{(' (Δsteps ' + ','.join(f'{d:+d}' for d in c['step_deltas']) + ')') if c['step_deltas'] else ''} | "
                                 f"{c['flips_rec_success_to_fail'] or '-'} | {c['flips_rec_fail_to_success'] or '-'} | "
                                 f"{len(c['indep_success_mismatch'])} |")
                    if v not in ("base", "cpu"):
                        continue  # only the primary invocation goes into audit_repro.json
                    ok = [e for e in fresh["per_episode"] if e.get("success")]
                    ti = {"type": "independent re-run by auditor (exp/audit_repro/repro_eval.py, own episode loop)"}
                    if method == "bc_dagger":
                        ti.update(ckpt=CKPT[task], ckpt_sha256=sha256(CKPT[task]),
                                  n_exec=fresh["config"]["n_exec"] or "ckpt default (2)", device="cpu", torch_threads=1)
                    else:
                        ti.update(baseline_files_sha256_match_FROZEN_PARAMS=True)
                    out_recs.append({
                        "method": f"{method}_repro", "task": task, "condition": cond, "seeds": fresh["seeds"],
                        "episodes": fresh["episodes"], "successes": fresh["successes"],
                        "success_rate": fresh["successes"] / fresh["episodes"],
                        "success_rate_wilson95": wilson(fresh["successes"], fresh["episodes"]),
                        "avg_steps_success": (sum(e["steps"] for e in ok) / len(ok)) if ok else None,
                        "train_info": ti,
                        "notes": "AUDIT reproduction (not a main-table record). Fresh run on test seeds 100000-100029 only; "
                                 "compared episode-by-episode with the recorded file afterwards.",
                        "recorded_file": os.path.relpath(rec_file, PROJ),
                        "recorded_successes_same_seeds": c["rec_succ"],
                        "comparison": {k: v2 for k, v2 in c.items() if k not in ("n",)},
                        "wall_time_s": fresh["wall_time_s"],
                        "per_episode": [{k: e.get(k) for k in ("seed", "success", "steps", "indep_success", "act_sha1",
                                                                  "obs0_sha1")} for e in fresh["per_episode"]],
                    })
    print("\n".join(lines))
    if False:  # results/audit_repro.json is written by build_json.py (all runs); this script only prints the table
        p = f"{PROJ}/results/audit_repro.json"
        with open(p + ".tmp", "w") as f:
            json.dump(out_recs, f, indent=1)
        os.replace(p + ".tmp", p)
        print(f"\nwrote {p} ({len(out_recs)} records)")


if __name__ == "__main__":
    main()
