"""Paired (same test seeds) comparisons student vs rule-based: exact McNemar, Wilson CIs, step ratios on common successes."""
import json, math, glob
from pathlib import Path
R = Path("/home/qhhu/yushi/proj/results")

def load(method, task, cond, files):
    for f in files:
        d = json.load(open(R / f))
        recs = d if isinstance(d, list) else [d]
        for r in recs:
            if r.get("method") == method and r.get("task") == task and r.get("condition") == cond and r.get("seeds", [0])[0] == 100000:
                eps = r.get("per_episode") or r.get("episodes_detail")
                return {e["seed"]: (bool(e["success"]), e["steps"]) for e in eps}
    return None

def mcnemar(b, c):
    n = b + c
    if n == 0: return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * p)

def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (100 * (c - h), 100 * (c + h))

students = {
    "lift": [("bc_dagger", ["exp_lift_test.json"]), ("bc_dagger_explore", ["exp_push_test.json"]), ("bc_dagger_seed1", ["exp_lift_seeds.json"]), ("bc_dagger_seed2", ["exp_lift_seeds.json"]), ("abl_full_ref", ["exp_ablation_test.json"]), ("abl_bc_equal_data", ["exp_ablation_test.json"]), ("abl_no_wrist", ["exp_ablation_test.json"])],
    "stack": [("bc_dagger", ["exp_stack_test.json"]), ("bc_dagger_explore", ["exp_push_test.json"]), ("bc_dagger_seed1", ["exp_stack_seeds.json"]), ("bc_dagger_seed2", ["exp_stack_seeds.json"]), ("abl_full_ref", ["exp_ablation_test.json"]), ("abl_bc_equal_data", ["exp_ablation_test.json"]), ("abl_no_wrist", ["exp_ablation_test.json"])],
    "sort": [("bc_dagger", ["exp_sort_test.json"]), ("bc_dagger_explore", ["exp_push_test.json"]), ("bc_dagger_seed1", ["exp_sort_seeds.json"]), ("bc_dagger_seed2", ["exp_sort_seeds.json"])],
}
out = []
for task, sl in students.items():
    for cond in ("nominal", "real_perturb", "hard_perturb"):
        base = {m: load(m, task, cond, [f"baseline_{m}_{task}_{cond}.json"]) for m in ("rule_based", "rule_based_front")}
        for sm, files in sl:
            s = load(sm, task, cond, files)
            if s is None: continue
            ks = sum(v[0] for v in s.values())
            row = [task, cond, sm, ks]
            for bm, b in base.items():
                kb = sum(v[0] for v in b.values())
                s_only = sum(1 for x in s if s[x][0] and not b[x][0])
                b_only = sum(1 for x in s if b[x][0] and not s[x][0])
                both = [x for x in s if s[x][0] and b[x][0]]
                ratio = (sum(b[x][1] for x in both) / len(both)) / (sum(s[x][1] for x in both) / len(both)) if both else float('nan')
                row += [kb, s_only, b_only, mcnemar(s_only, b_only), ratio, len(both)]
            out.append(row)
print(f"{'task':5s} {'cond':12s} {'student':18s} {'S':>3s} | {'RB':>3s} {'S>RB':>4s} {'RB>S':>4s} {'p':>7s} {'stepRB/S':>8s} | {'RBF':>3s} {'S>F':>4s} {'F>S':>4s} {'p':>7s} {'stepF/S':>8s}")
for r in out:
    t, c, m, ks, kb, so, bo, p, rat, nb, kf, so2, fo, p2, rat2, nb2 = r
    print(f"{t:5s} {c:12s} {m:18s} {ks:3d} | {kb:3d} {so:4d} {bo:4d} {p:7.4f} {rat:8.2f} | {kf:3d} {so2:4d} {fo:4d} {p2:7.4f} {rat2:8.2f}")
json.dump(out, open("/home/qhhu/yushi/proj/exp/audit_fairness/out/paired_stats.json", "w"), indent=0)
