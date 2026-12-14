"""Collision-adjusted sort table for ALL methods on the confirmatory seeds, from the evaluator-side proximity side files
(confirm_eval: exp/confirm_eval/prox, r2_sort: exp/r2_sort/prox). Same definition as confirm_eval/tools/collisions.py:
adjusted success = official success AND n_steps_lt1cm == 0 (mesh-surface distance < 1 cm at any step, which includes
every interpenetration step); interpenetration = >= 1 step < 1.5 mm. Every side file is cross-checked against the
official per-episode record (success, steps). Optional: compare against an audit re-run directory (argv[1])."""
import json, glob, os, sys, math
from scipy.stats import binomtest
P = "/home/qhhu/yushi/proj"
R = f"{P}/results"
SEEDS = list(range(100100, 100200))
CONDS = ("nominal", "real_perturb", "hard_perturb")
R1 = ["privileged_expert", "rule_based", "rule_based_front", "bc", "bc_dagger", "bc_dagger_seed1", "bc_dagger_seed2", "bc_dagger_explore"]
R2 = ["bc_v2", "bc_dagger_v2", "bc_dagger_v2_seed1"]

def official(m, c):
    if m == "privileged_expert":
        for r in json.load(open(f"{R}/confirm_teacher.json")):
            if r["task"] == "sort" and r["condition"] == c:
                f = set(r["failed_seeds"]); return {s: (s not in f, None) for s in SEEDS}
    if m.startswith("rule_based"):
        r = json.load(open(f"{R}/confirm_baseline_{m}_sort_{c}.json"))
        return {int(e["seed"]): (bool(e["success"]), int(e["steps"])) for e in r["episodes_detail"]}
    f = f"{R}/r2_sort_confirm.json" if m in R2 else f"{R}/confirm_sort.json"
    for r in json.load(open(f)):
        if r["method"] == m and r["condition"] == c:
            return {int(e["seed"]): (bool(e["success"]), int(e["steps"])) for e in r["per_episode"]}

def sidedir(m, c):
    if m == "privileged_expert":
        return f"{P}/exp/confirm_eval/prox/privileged_expert_sort/{c}"
    if m in R2:
        return f"{P}/exp/r2_sort/prox/{m}_sort_{c}"
    return f"{P}/exp/confirm_eval/prox/{m}_sort_{c}"

out = {}
problems = []
for m in R1 + R2:
    for c in CONDS:
        off = official(m, c)
        side = {}
        for f in glob.glob(f"{sidedir(m, c)}/*.json"):
            e = json.load(open(f)); side[e["seed"]] = e
        miss = [s for s in SEEDS if s not in side]
        bad = [s for s in SEEDS if s in side and (side[s]["eval_success"] != off[s][0] or side[s]["success_tracker"] != off[s][0]
               or side[s]["steps_tracker"] != side[s]["eval_steps"] or (off[s][1] is not None and side[s]["eval_steps"] != off[s][1]))]
        if miss or bad:
            problems.append((m, c, miss, bad))
        raw = {s: off[s][0] for s in SEEDS}
        adj = {s: off[s][0] and side[s]["n_steps_lt1cm"] == 0 for s in SEEDS}
        pen_only = {s: off[s][0] and side[s]["n_steps_interpenetration"] == 0 for s in SEEDS}
        out[(m, c)] = dict(raw=raw, adj=adj, pen_only=pen_only,
                           n_lt1=sum(side[s]["n_steps_lt1cm"] > 0 for s in SEEDS),
                           n_pen=sum(side[s]["n_steps_interpenetration"] > 0 for s in SEEDS),
                           n_box=sum(side[s]["n_steps_box_overlap"] > 0 for s in SEEDS),
                           removed=[s for s in SEEDS if raw[s] and not adj[s]],
                           lt1_seeds=[s for s in SEEDS if side[s]["n_steps_lt1cm"] > 0],
                           pen_seeds=[s for s in SEEDS if side[s]["n_steps_interpenetration"] > 0],
                           min_d=min(side[s]["min_dist_m"] for s in SEEDS if side[s]["min_dist_m"] is not None),
                           side=side)

def wilson(k, n=100, z=1.959963984540054):
    p = k / n; den = 1 + z * z / n; cc = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0, cc - h), min(1, cc + h)

def mcn(a, b):
    x = sum(1 for s in SEEDS if a[s] and not b[s]); y = sum(1 for s in SEEDS if b[s] and not a[s])
    return x, y, (1.0 if x + y == 0 else min(1.0, binomtest(min(x, y), x + y, 0.5).pvalue))

def holm(ps):
    m = len(ps); order = sorted(range(m), key=lambda i: ps[i]); adj = [0] * m; run = 0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[i])); adj[i] = run
    return adj

print("PROBLEMS (missing side files / mismatches vs official):", problems)
print("| method | raw n/r/h | adjusted <1 cm n/r/h | interpen-only n/r/h | eps interpen n/r/h | eps <1 cm n/r/h | eps box-overlap n/r/h |")
print("|---|---|---|---|---|---|---|")
for m in R1 + R2:
    g = lambda f: " / ".join(str(f(out[(m, c)])) for c in CONDS)
    print(f"| {m} | {g(lambda d: sum(d['raw'].values()))} | {g(lambda d: sum(d['adj'].values()))} | "
          f"{g(lambda d: sum(d['pen_only'].values()))} | {g(lambda d: d['n_pen'])} | {g(lambda d: d['n_lt1'])} | {g(lambda d: d['n_box'])} |")
print()
for m in R2:
    for c in CONDS:
        d = out[(m, c)]
        print(m, c, "eps<1cm", d["lt1_seeds"], "interpen", d["pen_seeds"], "successes removed", d["removed"], "min dist cm", round(d["min_d"] * 100, 2))
print()
tests = []
for c in CONDS:
    for m in R2:
        for b in ("rule_based", "rule_based_front"):
            x, y, p = mcn(out[(m, c)]["adj"], out[(b, c)]["adj"])
            tests.append(["adj", c, m, b, sum(out[(m, c)]["adj"].values()), sum(out[(b, c)]["adj"].values()), x, y, p])
    for m, r1 in (("bc_v2", "bc"), ("bc_dagger_v2", "bc_dagger"), ("bc_dagger_v2_seed1", "bc_dagger_seed1")):
        x, y, p = mcn(out[(m, c)]["adj"], out[(r1, c)]["adj"])
        tests.append(["adj", c, m, r1, sum(out[(m, c)]["adj"].values()), sum(out[(r1, c)]["adj"].values()), x, y, p])
for t, h in zip(tests, holm([t[-1] for t in tests])):
    t.append(h)
    print(f"{t[1]:13s} {t[2]:18s} vs {t[3]:16s} adjusted {t[4]} vs {t[5]} ({t[6]}/{t[7]}) p={t[8]:.3g} holm(27)={h:.3g}")
json.dump(dict(problems=problems,
               cells={f"{m}/{c}": {k: (v if k not in ("raw", "adj", "pen_only", "side") else None) for k, v in d.items() if k != "side"} |
                      {"raw_k": sum(d["raw"].values()), "adj_k": sum(d["adj"].values()), "pen_only_k": sum(d["pen_only"].values()),
                       "adj_wilson": wilson(sum(d["adj"].values()))} for (m, c), d in out.items()},
               tests=tests), open(f"{P}/exp/audit_r2_protocol/sort_collisions.json", "w"), indent=1, default=str)

# optional comparison with an audit re-run
if len(sys.argv) > 1:
    rr = sys.argv[1]
    print("\n=== comparison with audit re-run in", rr)
    for m in R2:
        for c in CONDS:
            d = f"{rr}/prox/{m}_sort_{c}"
            files = glob.glob(f"{d}/*.json")
            if not files:
                continue
            nm, mism = 0, []
            for f in files:
                e = json.load(open(f)); s = e["seed"]; o = out[(m, c)]["side"][s]
                keys = ("eval_success", "eval_steps", "min_dist_m", "n_steps_lt1cm", "n_steps_interpenetration", "n_steps_box_overlap", "min_hull_m")
                if all(e[k] == o[k] for k in keys):
                    nm += 1
                else:
                    mism.append((s, {k: (o[k], e[k]) for k in keys if e[k] != o[k]}))
            print(f"{m} {c}: {nm}/{len(files)} episodes identical (success, steps, min dist, <1cm steps, interpen steps, box, hull)", mism[:5])
