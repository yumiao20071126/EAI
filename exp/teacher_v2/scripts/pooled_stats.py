"""Pooled iteration-2 comparison v1 vs v2 over the replicates (val seeds 50000-50099), Fisher exact test per condition
and pooled; also per-seed paired counts (same val seeds) for each replicate."""
import json
from scipy.stats import fisher_exact

R = "/home/qhhu/yushi/proj/results/"
arms = {"v1": ["teacher_v2_ab_stack_v1", "teacher_v2_ab_stack_rep2_v1"],
        "v2": ["teacher_v2_ab_stack_v2", "teacher_v2_ab_stack_rep2_v2"],
        "v2r": ["teacher_v2_ab_stack_v2r"]}


def last_iter(name, cond):
    recs = json.load(open(R + name + ".json"))
    recs = [r for r in recs if r["condition"] == cond and r["method"].startswith("dagger_iter2")]
    return recs[-1] if recs else None


tot = {}
for arm, names in arms.items():
    for cond in ("nominal", "real_perturb"):
        for n in names:
            r = last_iter(n, cond)
            if r is None:
                continue
            k = (arm, cond)
            s, e = tot.get(k, (0, 0))
            tot[k] = (s + r["successes"], e + r["episodes"])
for k, v in sorted(tot.items()):
    print(k, f"{v[0]}/{v[1]} = {v[0] / v[1]:.3f}")
for cond in ("nominal", "real_perturb", "both"):
    def get(arm):
        if cond == "both":
            a = tot[(arm, "nominal")]; b = tot[(arm, "real_perturb")]
            return a[0] + b[0], a[1] + b[1]
        return tot[(arm, cond)]
    s1, n1 = get("v1"); s2, n2 = get("v2")
    odds, p = fisher_exact([[s2, n2 - s2], [s1, n1 - s1]])
    print(f"v2 vs v1 pooled ({cond}): {s2}/{n2} vs {s1}/{n1}, diff {100 * (s2 / n2 - s1 / n1):+.1f} pts, Fisher p = {p:.3f}")
# paired per seed (same val seed, same condition), per replicate
for i, (a, b) in enumerate(zip(arms["v1"], arms["v2"])):
    for cond in ("nominal", "real_perturb"):
        ra, rb = last_iter(a, cond), last_iter(b, cond)
        if ra is None or rb is None:
            continue
        pa = {e["seed"]: e["success"] for e in ra["per_episode"]}
        pb = {e["seed"]: e["success"] for e in rb["per_episode"]}
        only_v2 = sum(pb[s] and not pa[s] for s in pa)
        only_v1 = sum(pa[s] and not pb[s] for s in pa)
        print(f"rep{i + 1} {cond}: discordant seeds v2-only {only_v2}, v1-only {only_v1}")
