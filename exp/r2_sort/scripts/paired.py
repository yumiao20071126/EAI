"""Paired exact McNemar tests on the confirmatory seeds 100100-100199 (sort): r2_sort students vs rule_based,
rule_based_front and the round-1 students, raw success and collision-adjusted success (success AND arms never < 1 cm).
Read-only.   python exp/r2_sort/scripts/paired.py
"""
import glob
import json
import math

PROJ = "/home/qhhu/yushi/proj"
R = f"{PROJ}/results"
SEEDS = range(100100, 100200)
CONDS = ("nominal", "real_perturb", "hard_perturb")


def mcnemar(a, b):
    ao = sum(1 for s in SEEDS if a[s] and not b[s])
    bo = sum(1 for s in SEEDS if b[s] and not a[s])
    n = ao + bo
    if n == 0:
        return ao, bo, 1.0
    p = sum(math.comb(n, i) for i in range(0, min(ao, bo) + 1)) / 2 ** n * 2
    return ao, bo, min(1.0, p)


def mine(method, cond):
    recs = [r for r in json.load(open(f"{R}/r2_sort_confirm.json")) if r["method"] == method and r["condition"] == cond]
    if not recs:
        return None
    assert len(recs) == 1 and recs[0]["seeds"] == [100100, 100199]
    raw = {e["seed"]: bool(e["success"]) for e in recs[0]["per_episode"]}
    adj = {}
    for s in SEEDS:
        e = json.load(open(f"{PROJ}/exp/r2_sort/prox/{method}_sort_{cond}/{s}.json"))
        assert e["eval_success"] == raw[s]
        adj[s] = raw[s] and e["n_steps_lt1cm"] == 0
    return raw, adj


COLL = json.load(open(f"{R}/confirm_sort_collisions.json"))


def other(method, cond):
    key = f"{method}/{cond}"
    rows = COLL["episodes_by_cell"].get(key)
    if rows is None:
        return None
    raw = {r["seed"]: bool(r["success"]) for r in rows}
    adj = {r["seed"]: bool(r["collision_adjusted_success"]) for r in rows}
    assert sorted(raw) == list(SEEDS)
    return raw, adj


def main():
    print("| r2 model | condition | comparator | raw: k vs k (A-only/B-only, p) | collision-adjusted: k vs k (A-only/B-only, p) |")
    print("|---|---|---|---|---|")
    for m, comps in (("bc_dagger_v2", ("rule_based", "rule_based_front", "bc_dagger", "bc_dagger_explore")),
                     ("bc_dagger_v2_seed1", ("rule_based", "rule_based_front", "bc_dagger_seed1")),
                     ("bc_v2", ("rule_based", "rule_based_front", "bc"))):
        for c in CONDS:
            a = mine(m, c)
            if a is None:
                continue
            for o in comps:
                b = other(o, c)
                if b is None:
                    continue
                cols = []
                for i in (0, 1):
                    ao, bo, p = mcnemar(a[i], b[i])
                    cols.append(f"{sum(a[i].values())} vs {sum(b[i].values())} ({ao}/{bo}, p={p:.2g})")
                print(f"| {m} | {c} | {o} | {cols[0]} | {cols[1]} |")
    a0 = {c: mine("bc_dagger_v2", c) for c in CONDS}
    a1 = {c: mine("bc_dagger_v2_seed1", c) for c in CONDS}
    if all(a1.values()):
        print("\n| condition | bc_dagger_v2 vs bc_dagger_v2_seed1 (raw) |\n|---|---|")
        for c in CONDS:
            ao, bo, p = mcnemar(a0[c][0], a1[c][0])
            print(f"| {c} | {sum(a0[c][0].values())} vs {sum(a1[c][0].values())} ({ao}/{bo}, p={p:.2g}) |")


if __name__ == "__main__":
    main()
