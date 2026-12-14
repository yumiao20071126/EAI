import json, glob, os
R = "/home/qhhu/yushi/proj/results/"
OUT = "/home/qhhu/yushi/proj/exp/audit_fairness/out/"
src = {"bc_dagger": {"lift": "exp_lift_test.json", "stack": "exp_stack_test.json", "sort": "exp_sort_test.json"},
       "bc_dagger_explore": {t: "exp_push_test.json" for t in ("lift", "stack", "sort")}}
def official(method, task, cond):
    if method in ("rule_based", "rule_based_front", "teacher"):
        if method == "teacher":
            return None
        d = json.load(open(R + f"baseline_{method}_{task}_{cond}.json"))
        return {e["seed"]: (e["success"], e["steps"]) for e in d["episodes_detail"]}
    d = json.load(open(R + src[method][task]))
    for r in d:
        if r["method"] == method and r["task"] == task and r["condition"] == cond:
            return {e["seed"]: (e["success"], e["steps"]) for e in r["per_episode"]}
rows = []
for f in sorted(glob.glob(OUT + "*.json")):
    tag = os.path.basename(f)[:-5]
    if tag.startswith(("t2x_", "refine_", "paired")): continue
    task, rest = tag.split("_", 1)
    for cond in ("nominal", "real_perturb", "hard_perturb"):
        if rest.endswith(cond):
            method = rest[: -len(cond) - 1]; break
    off = official(method, task, cond)
    d = json.load(open(f))
    eps = d["episodes"]
    if off is None:
        print(f"{tag:42s} mine {sum(e['success'] for e in eps)}/{len(eps)} (no per-episode official record)"); continue
    same_s = sum(off[e["seed"]][0] == e["success"] for e in eps)
    same_steps = sum(off[e["seed"]] == (e["success"], e["steps"]) for e in eps)
    offk = sum(off[e["seed"]][0] for e in eps)
    mism = [(e["seed"], off[e["seed"]], (e["success"], e["steps"])) for e in eps if off[e["seed"]][0] != e["success"]]
    print(f"{tag:42s} mine {sum(e['success'] for e in eps):2d}/{len(eps)} official(same seeds) {offk:2d}/{len(eps)} | outcome agree {same_s}/{len(eps)} identical steps {same_steps}/{len(eps)} {mism[:3]}")
