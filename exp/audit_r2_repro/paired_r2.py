"""Paired exact McNemar tests of the round-2 students vs the rule-based controllers on the recorded confirmatory
seeds 100100-100199 (records verified episode-by-episode on 100100-100129 by this audit). Sort: raw and
collision-adjusted (success AND arms never < 1 cm). Writes exp/audit_r2_repro/paired_r2.md / .json."""
import json
import os
from math import comb

PROJ = "/home/qhhu/yushi/proj"
os.chdir(PROJ)
TASKS = ("lift", "stack", "sort")
CONDS = ("nominal", "real_perturb", "hard_perturb")
STUDENTS = ("bc_dagger_v2", "bc_dagger_v2_seed1", "bc_v2")
BASES = ("rule_based", "rule_based_front")


def mcnemar_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def student_eps(m, t, c):
    recs = [r for r in json.load(open(f"results/r2_{t}_confirm.json")) if r["method"] == m and r["condition"] == c]
    assert len(recs) == 1
    eps = {e["seed"]: bool(e["success"]) for e in recs[0]["per_episode"]}
    if t == "sort":  # collision-adjusted from the side files written during the single official run
        adj = {}
        for s in eps:
            p = json.load(open(f"exp/r2_sort/prox/{m}_sort_{c}/{s}.json"))
            assert p["eval_seed"] == s and bool(p["eval_success"]) == eps[s]
            adj[s] = eps[s] and p["n_steps_lt1cm"] == 0
        return eps, adj
    return eps, None


COLL = json.load(open("results/confirm_sort_collisions.json"))


def base_eps(m, t, c):
    d = json.load(open(f"results/confirm_baseline_{m}_{t}_{c}.json"))
    eps = {e["seed"]: bool(e["success"]) for e in d["episodes_detail"]}
    if t == "sort":
        cell = {e["seed"]: e for e in COLL["episodes_by_cell"][f"{m}/{c}"]}
        assert all(bool(cell[s]["success"]) == eps[s] for s in eps)
        return eps, {s: eps[s] and cell[s]["n_steps_lt1cm"] == 0 for s in eps}
    return eps, None


rows = []
for t in TASKS:
    for c in CONDS:
        B = {m: base_eps(m, t, c) for m in BASES}
        for s in STUDENTS:
            S, Sadj = student_eps(s, t, c)
            assert sorted(S) == list(range(100100, 100200))
            for m in BASES:
                for kind, a, b_ in (("raw", S, B[m][0]), ("adj<1cm", Sadj, B[m][1])):
                    if a is None:
                        continue
                    seeds = sorted(a)
                    b = sum(a[x] and not b_[x] for x in seeds)
                    cc = sum((not a[x]) and b_[x] for x in seeds)
                    p = mcnemar_p(b, cc)
                    ks, kb = sum(a.values()), sum(b_[x] for x in seeds)
                    verdict = "tie" if ks == kb and b == cc == 0 else (
                        ("student better" if ks > kb else "student worse") if p < 0.05 else "n.s.")
                    rows.append(dict(task=t, condition=c, student=s, baseline=m, kind=kind, k_student=ks, k_base=kb,
                                     student_only=b, base_only=cc, p=p, verdict=verdict))

lines = ["| task | condition | student | vs | success | student k/100 | baseline k/100 | student-only / baseline-only | "
         "exact McNemar p | verdict |", "|" + "---|" * 10]
for r in rows:
    lines.append(f"| {r['task']} | {r['condition']} | {r['student']} | {r['baseline']} | {r['kind']} | {r['k_student']} | "
                 f"{r['k_base']} | {r['student_only']} / {r['base_only']} | {r['p']:.2g} | {r['verdict']} |")
summ = {}
for r in rows:
    if r["student"] == "bc_v2":
        continue
    key = (r["baseline"], r["kind"])
    d = summ.setdefault(key, {"student better": 0, "student worse": 0, "n.s.": 0, "tie": 0})
    d[r["verdict"]] += 1
lines.append("\nFinal round-2 students (bc_dagger_v2, bc_dagger_v2_seed1), p < 0.05 uncorrected:")
for (m, kind), d in summ.items():
    lines.append(f"- vs {m} ({kind}): {d}")
open("exp/audit_r2_repro/paired_r2.md", "w").write("\n".join(lines) + "\n")
json.dump(rows, open("exp/audit_r2_repro/paired_r2.json", "w"), indent=1)
print("\n".join(lines))
