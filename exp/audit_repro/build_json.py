"""Build results/audit_repro.json from every auditor run in exp/audit_repro/cells (SPEC: record every eval).
All method names end in _repro so the report builder never matches them to a main-table row."""
from __future__ import annotations

import hashlib
import json
import math
import os

PROJ = "/home/qhhu/yushi/proj"
C = f"{PROJ}/exp/audit_repro/cells"
TASKS = ("lift", "stack", "sort")
CONDS = ("nominal", "real_perturb")
CK = {"lift": "exp/exp_lift/main/ckpt/iter6/ckpt_last.pt", "stack": "exp/exp_stack/main/ckpt/iter6/ckpt_last.pt",
      "sort": "exp/exp_sort/cont/ckpt/iter7/ckpt_last.pt"}
CKX = {"lift": "exp/exp_push/lift_b/ckpt/iter2/ckpt_last.pt", "stack": "exp/exp_push/stack_a/ckpt/iter6/ckpt_last.pt",
       "sort": "exp/exp_push/sort_b/ckpt/iter5/ckpt_last.pt"}


def sha256(p):
    h = hashlib.sha256()
    with open(os.path.join(PROJ, p), "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 3), round(c + h, 3)]


def recorded(kind, task, cond):
    if kind in ("bc_dagger", "bc_dagger_explore"):
        f = f"{PROJ}/results/exp_{task}_test.json" if kind == "bc_dagger" else f"{PROJ}/results/exp_push_test.json"
        r = [x for x in json.load(open(f)) if x["method"] == kind and x["task"] == task and x["condition"] == cond]
        assert len(r) == 1
        return {e["seed"]: (bool(e["success"]), int(e["steps"])) for e in r[0]["per_episode"]}, f
    f = f"{PROJ}/results/baseline_{kind}_{task}_{cond}.json"
    return {e["seed"]: (bool(e["success"]), int(e["steps"])) for e in json.load(open(f))["episodes_detail"]}, f


# (file pattern, method name, recorded kind, ckpt map, description, primary?)
VARIANTS = [
    ("student_cpu_{t}_{c}.json", "bc_dagger_repro", "bc_dagger", CK, "CPU inference, 1 torch thread/worker, 6 workers "
     "(same numeric config as the recorded test run)", True),
    ("rule_based_{t}_{c}.json", "rule_based_repro", "rule_based", None, "frozen baseline code, own episode loop", True),
    ("rule_based_front_{t}_{c}.json", "rule_based_front_repro", "rule_based_front", None,
     "frozen baseline code (use_wrist=False, wrist_place_refine=False), own episode loop", True),
    ("student_gpu_{t}_{c}.json", "bc_dagger_gpu_repro", "bc_dagger", CK, "SUPPLEMENTARY: GPU (cuda:0) inference, "
     "CPU network evaluated in shadow to measure numeric drift", False),
    ("student_cpu4t_{t}_{c}.json", "bc_dagger_cpu4threads_repro", "bc_dagger", CK, "SUPPLEMENTARY: CPU inference, "
     "4 torch threads/worker, 2 workers", False),
    ("explore_cpu_{t}_{c}.json", "bc_dagger_explore_repro", "bc_dagger_explore", CKX, "SUPPLEMENTARY: exp_push "
     "student (alternative 'ours' source), CPU 1 thread/worker", False),
    ("full100_student_cpu_{t}_{c}.json", "bc_dagger_repro", "bc_dagger", CK, "SUPPLEMENTARY: all 100 test seeds, CPU "
     "1 thread/worker (same numeric config as recorded)", False),
    ("full100_student_gpu_{t}_{c}.json", "bc_dagger_gpu_repro", "bc_dagger", CK, "SUPPLEMENTARY: all 100 test seeds, "
     "GPU inference", False),
    ("full100_student_cpu4t_{t}_{c}.json", "bc_dagger_cpu4threads_repro", "bc_dagger", CK, "SUPPLEMENTARY: all 100 "
     "test seeds, CPU 4 threads/worker", False),
]


def main():
    recs = []
    for pat, method, kind, ckmap, desc, primary in VARIANTS:
        for t in TASKS:
            for c in CONDS:
                p = os.path.join(C, pat.format(t=t, c=c))
                if not os.path.exists(p):
                    continue
                fr = json.load(open(p))
                rm, rfile = recorded(kind, t, c)
                eps = fr["per_episode"]
                ident = sum(1 for e in eps if rm[e["seed"]] == (bool(e["success"]), int(e["steps"])))
                sf = [e["seed"] for e in eps if rm[e["seed"]][0] and not e["success"]]
                fs = [e["seed"] for e in eps if not rm[e["seed"]][0] and e["success"]]
                ok = [e for e in eps if e["success"]]
                k, n = len(ok), len(eps)
                ti = {"type": "auditor re-run (exp/audit_repro/repro_eval.py, own episode loop)", "variant": desc,
                      "argv": fr.get("argv")}
                if ckmap:
                    ti.update(ckpt=ckmap[t], ckpt_sha256=sha256(ckmap[t]), n_exec=fr["config"]["n_exec"] or 2,
                              device=fr["config"]["device"], torch_threads=fr["config"]["threads"])
                recs.append({
                    "method": method, "task": t, "condition": c, "seeds": fr["seeds"], "episodes": n, "successes": k,
                    "success_rate": k / n, "success_rate_wilson95": wilson(k, n),
                    "avg_steps_success": (sum(e["steps"] for e in ok) / k) if k else None,
                    "train_info": ti, "primary_audit_cell": primary,
                    "notes": "AUDIT reproduction record - not a main-table result. Compared episode-by-episode with the "
                             "recorded file only after the run.",
                    "recorded_file": os.path.relpath(rfile, PROJ),
                    "recorded_successes_same_seeds": sum(rm[e["seed"]][0] for e in eps),
                    "episodes_identical_to_recorded": ident,
                    "flips_recorded_success_to_fail": sf, "flips_recorded_fail_to_success": fs,
                    "indep_success_check_mismatches": [e["seed"] for e in eps
                                                       if e.get("indep_success") is not None
                                                       and bool(e["indep_success"]) != bool(e["success"])],
                    "errored_episodes": sum("error" in e for e in eps),
                    "wall_time_s": fr["wall_time_s"],
                    "per_episode": [{kk: e.get(kk) for kk in ("seed", "success", "steps", "indep_success", "act_sha1",
                                                              "shadow_max_abs_rad")} for e in eps],
                })
    out = f"{PROJ}/results/audit_repro.json"
    with open(out + ".tmp", "w") as f:
        json.dump(recs, f, indent=1)
    os.replace(out + ".tmp", out)
    print(f"wrote {out}: {len(recs)} records ({sum(r['primary_audit_cell'] for r in recs)} primary 30-seed cells)")


if __name__ == "__main__":
    main()
