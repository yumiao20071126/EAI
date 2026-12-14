"""Supplementary comparisons (auditor): student inference variants (GPU, 4 CPU threads), exp_push's bc_dagger_explore,
and the 100-seed student re-run, each compared episode-by-episode with the recorded test files. Prints markdown and
writes exp/audit_repro/supp_summary.json."""
from __future__ import annotations

import json
import os
import statistics

PROJ = "/home/qhhu/yushi/proj"
C = f"{PROJ}/exp/audit_repro/cells"
TASKS = ("lift", "stack", "sort")
CONDS = ("nominal", "real_perturb")


def rec_map(task, cond, method="bc_dagger", fname=None):
    f = fname or f"{PROJ}/results/exp_{task}_test.json"
    recs = [r for r in json.load(open(f)) if r["method"] == method and r["task"] == task and r["condition"] == cond]
    assert len(recs) == 1
    return {e["seed"]: (bool(e["success"]), int(e["steps"])) for e in recs[0]["per_episode"]}


def cmp(fresh_path, rm, base_path=None):
    fr = json.load(open(fresh_path))
    eps = fr["per_episode"]
    base = None
    if base_path and os.path.exists(base_path):
        base = {e["seed"]: e for e in json.load(open(base_path))["per_episode"]}
    ident = sd = 0
    flips_sf, flips_fs, deltas = [], [], []
    act_same = 0
    for e in eps:
        rs, rst = rm[e["seed"]]
        if rs == e["success"] and rst == e["steps"]:
            ident += 1
        elif rs == e["success"]:
            sd += 1
            deltas.append(e["steps"] - rst)
        elif rs:
            flips_sf.append(e["seed"])
        else:
            flips_fs.append(e["seed"])
        if base is not None and base[e["seed"]].get("act_sha1") == e.get("act_sha1"):
            act_same += 1
    out = dict(n=len(eps), fresh=sum(e["success"] for e in eps), rec=sum(rm[e["seed"]][0] for e in eps),
               identical=ident, same_outcome_diff_steps=sd, step_deltas=deltas, flips_rec_S_to_F=flips_sf,
               flips_rec_F_to_S=flips_fs, errors=sum("error" in e for e in eps))
    if base is not None:
        out["identical_action_sequence_vs_cpu1t_run"] = act_same
    sh = [e["shadow_max_abs_rad"] for e in eps if "shadow_max_abs_rad" in e]
    if sh:
        out["shadow_max_abs_rad_max"] = max(sh)
        out["shadow_max_abs_rad_median"] = statistics.median(sh)
        out["shadow_first_query_max_abs_rad_median"] = statistics.median(e["shadow_first_query_max_abs_rad"] for e in eps)
        out["shadow_first_query_max_abs_rad_max"] = max(e["shadow_first_query_max_abs_rad"] for e in eps)
    return out


def main():
    summary = {}
    print("| variant | task | condition | fresh k/n | recorded k/n | identical eps | same outcome diff steps (Δ) | flips S->F | flips F->S | "
          "identical action seq vs CPU-1thread run | GPU-vs-CPU net output max|Δ| (rad): first query median / max over episode, max |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for var, pat, method, fname, base in [
            ("gpu (cuda, CPU shadow)", "student_gpu_{t}_{c}.json", "bc_dagger", None, "student_cpu_{t}_{c}.json"),
            ("cpu 4 threads/worker", "student_cpu4t_{t}_{c}.json", "bc_dagger", None, "student_cpu_{t}_{c}.json"),
            ("bc_dagger_explore (exp_push) cpu", "explore_cpu_{t}_{c}.json", "bc_dagger_explore",
             f"{PROJ}/results/exp_push_test.json", None),
            ("bc_dagger 100 seeds cpu", "full100_student_cpu_{t}_{c}.json", "bc_dagger", None, None)]:
        for t in TASKS:
            for c in CONDS:
                p = os.path.join(C, pat.format(t=t, c=c))
                if not os.path.exists(p):
                    print(f"| {var} | {t} | {c} | MISSING | | | | | | | |")
                    continue
                rm = rec_map(t, c, method, fname)
                o = cmp(p, rm, os.path.join(C, base.format(t=t, c=c)) if base else None)
                summary[f"{var}|{t}|{c}"] = o
                shadow = (f"{o['shadow_first_query_max_abs_rad_median']:.1e} / {o['shadow_max_abs_rad_median']:.1e}, "
                          f"{o['shadow_max_abs_rad_max']:.1e}") if "shadow_max_abs_rad_max" in o else "-"
                dl = (" (" + ",".join(f"{d:+d}" for d in o["step_deltas"]) + ")") if o["step_deltas"] else ""
                print(f"| {var} | {t} | {c} | {o['fresh']}/{o['n']} | {o['rec']}/{o['n']} | {o['identical']} | "
                      f"{o['same_outcome_diff_steps']}{dl} | {o['flips_rec_S_to_F'] or '-'} | {o['flips_rec_F_to_S'] or '-'} | "
                      f"{o.get('identical_action_sequence_vs_cpu1t_run', '-')} | {shadow} |")
    with open(f"{PROJ}/exp/audit_repro/supp_summary.json", "w") as f:
        json.dump(summary, f, indent=1)


if __name__ == "__main__":
    main()
