"""Compare the auditor's fresh cells (exp/audit_r2_repro/cells/*.json) episode by episode with the recorded
confirmatory per-episode outcomes, and build results/audit_r2_repro.json (method names suffixed _repro).
Run only AFTER the fresh runs are written (the runner never reads result files)."""
import glob
import json
import os
import sys

PROJ = "/home/qhhu/yushi/proj"
os.chdir(PROJ)
CELLS = "exp/audit_r2_repro/cells"
PREFIX = sys.argv[1] if len(sys.argv) > 1 else ""          # e.g. "" for main cells, "full100_" for supplementary
OUT_MD = sys.argv[2] if len(sys.argv) > 2 else "exp/audit_r2_repro/compare_main.md"


def recorded(method, task, cond):
    """-> (source file, {seed: (success, steps)}) of the official confirmatory record."""
    if method.startswith("rule_based"):
        src = f"results/confirm_baseline_{method}_{task}_{cond}.json"
        d = json.load(open(src))
        assert d["method"] == method and d["task"] == task and d["condition"] == cond, src
        return src, {e["seed"]: (bool(e["success"]), int(e["steps"])) for e in d["episodes_detail"]}
    src = f"results/r2_{task}_confirm.json"
    recs = [r for r in json.load(open(src)) if r["method"] == method and r["task"] == task and r["condition"] == cond]
    assert len(recs) == 1, (src, method, task, cond, len(recs))
    return src, {e["seed"]: (bool(e["success"]), int(e["steps"])) for e in recs[0]["per_episode"]}


rows, records = [], []
for f in sorted(glob.glob(f"{CELLS}/{PREFIX}*.json")):
    name = os.path.basename(f)[len(PREFIX):-5]
    if not PREFIX and name.startswith(("full100_", "cpu4t_", "gpu_", "rerun_")):
        continue
    c = json.load(open(f))
    task, cond = c["task"], c["condition"]
    method = c["label"].replace("_repro", "")
    for suf in ("_cpu4t", "_gpu", "_rerun", "_full100"):
        method = method.replace(suf, "")
    src, rec = recorded(method, task, cond)
    eps = c["per_episode"]
    same = flips = stepdiff = 0
    diffs = []
    for e in eps:
        rs, rn = rec[e["seed"]]
        if e["success"] == rs and e["steps"] == rn:
            same += 1
        else:
            if e["success"] != rs:
                flips += 1
            elif e["steps"] != rn:
                stepdiff += 1
            diffs.append(dict(seed=e["seed"], fresh=[e["success"], e["steps"]], recorded=[rs, rn]))
    k_rec = sum(rec[e["seed"]][0] for e in eps)
    k = sum(e["success"] for e in eps)
    indep_mis = sum(e.get("indep_success") != e["success"] for e in eps)
    final_mis = sum(e.get("success_final") != e["success"] for e in eps)
    row = dict(method=method, task=task, condition=cond, n=len(eps), fresh=k, recorded=k_rec, diff=k - k_rec,
               identical=same, flips=flips, step_only=stepdiff, indep_mismatch=indep_mis, final_mismatch=final_mis,
               errors=c["n_errors"], src=src, label=c["label"], settings=c["settings"], diffs=diffs)
    rows.append(row)
    succ = [e for e in eps if e["success"]]
    records.append({
        "method": c["label"], "task": task, "condition": cond, "seeds": c["seeds"], "episodes": len(eps),
        "successes": k, "success_rate": k / len(eps),
        "avg_steps_success": (sum(e["steps"] for e in succ) / len(succ)) if succ else None,
        "train_info": {"audited_method": method, "ckpt": c.get("ckpt"), "policy_info": c.get("policy_info"),
                       "kind": c["kind"]},
        "notes": ("AUDIT reproduction (round 2): auditor's own episode loop exp/audit_r2_repro/r2_repro_eval.py, only obs passed "
                  "to the policy; settings " + json.dumps(c["settings"]) + f". Compared with {src}. Not a main-table record."),
        "per_episode": [{k2: e.get(k2) for k2 in ("seed", "success", "steps", "indep_success", "act_sha1", "obs0_sha1")}
                        for e in eps],
        "comparison": {k2: row[k2] for k2 in ("recorded", "diff", "identical", "flips", "step_only", "indep_mismatch",
                                               "final_mismatch", "src", "diffs")},
        "primary_audit_cell": PREFIX == "",
        "wall_time_s": c["wall_time_s"],
    })

order = {"bc_dagger_v2": 0, "bc_dagger_v2_seed1": 1, "rule_based": 2, "rule_based_front": 3}
tord = {"lift": 0, "stack": 1, "sort": 2}
rows.sort(key=lambda r: (order.get(r["method"], 9), tord[r["task"]], r["condition"]))
lines = ["| method | task | condition | fresh k/n | recorded k/n | diff | identical (success+steps) | success flips | "
         "step-only diffs | indep. check mismatches | errors |", "|" + "---|" * 11]
for r in rows:
    lines.append(f"| {r['method']} | {r['task']} | {r['condition']} | {r['fresh']}/{r['n']} | {r['recorded']}/{r['n']} | "
                 f"{r['diff']:+d} | {r['identical']}/{r['n']} | {r['flips']} | {r['step_only']} | {r['indep_mismatch']} | "
                 f"{r['errors']} |")
tot = sum(r["n"] for r in rows)
lines.append(f"\nTotal: {sum(r['identical'] for r in rows)}/{tot} episodes identical; cells with |diff| > 2: "
             f"{[(r['method'], r['task'], r['condition'], r['diff']) for r in rows if abs(r['diff']) > 2] or 'none'}")
for r in rows:
    if r["diffs"]:
        lines.append(f"- {r['method']} {r['task']} {r['condition']}: " + "; ".join(
            f"seed {d['seed']} fresh {d['fresh']} vs recorded {d['recorded']}" for d in r["diffs"]))
open(OUT_MD, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
json.dump(records, open(f"exp/audit_r2_repro/records_{PREFIX or 'main'}.json", "w"), indent=1)
