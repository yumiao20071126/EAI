"""Paired statistics on the RECORDED 100-episode test cells (seeds 100000-100099; same seeds/perturbations for every
method): exact McNemar test student (bc_dagger) vs rule_based / rule_based_front, Wilson 95% CIs, and the paired
step ratio on episodes both methods solved. Read-only; prints markdown."""
from __future__ import annotations

import json
import math

PROJ = "/home/qhhu/yushi/proj"
TASKS = ("lift", "stack", "sort")
CONDS = ("nominal", "real_perturb", "hard_perturb")


def binom_two_sided(b, c):
    """Exact McNemar (binomial on discordant pairs), two-sided."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def load_student(task, cond, method="bc_dagger", fname=None):
    recs = [r for r in json.load(open(fname or f"{PROJ}/results/exp_{task}_test.json"))
            if r["method"] == method and r["task"] == task and r["condition"] == cond]
    assert len(recs) == 1, (task, cond, method, len(recs))
    return {e["seed"]: (bool(e["success"]), e["steps"]) for e in recs[0]["per_episode"]}


def load_base(method, task, cond):
    r = json.load(open(f"{PROJ}/results/baseline_{method}_{task}_{cond}.json"))
    return {e["seed"]: (bool(e["success"]), e["steps"]) for e in r["episodes_detail"]}


def main():
    print("| task | condition | student k/100 [95% CI] | vs | baseline k/100 | student-only wins | baseline-only wins | "
          "exact McNemar p | paired median step ratio (baseline/student, both solved) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for task in TASKS:
        for cond in CONDS:
            s = load_student(task, cond)
            for bm in ("rule_based", "rule_based_front"):
                b = load_base(bm, task, cond)
                seeds = sorted(set(s) & set(b))
                assert len(seeds) == 100
                ks, kb = sum(s[x][0] for x in seeds), sum(b[x][0] for x in seeds)
                so = sum(s[x][0] and not b[x][0] for x in seeds)
                bo = sum(b[x][0] and not s[x][0] for x in seeds)
                ratios = sorted(b[x][1] / s[x][1] for x in seeds if s[x][0] and b[x][0])
                med = ratios[len(ratios) // 2] if ratios else float("nan")
                lo, hi = wilson(ks, 100)
                print(f"| {task} | {cond} | {ks} [{100*lo:.0f}-{100*hi:.0f}] | {bm} | {kb} | {so} | {bo} | "
                      f"{binom_two_sided(so, bo):.2g} | {med:.2f} (n={len(ratios)}) |")


if __name__ == "__main__":
    main()
