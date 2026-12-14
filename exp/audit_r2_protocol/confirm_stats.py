"""Round-2 confirmatory statistics audit (seeds 100100-100199). Read-only on results/; writes
exp/audit_r2_protocol/confirm_stats.json. Integrity checks, table (k/100, Wilson 95% CI, avg steps), exact McNemar,
Newcombe paired-difference CI, Holm, seed spread, recipe-level pooled comparison."""
import json, glob, math, itertools, os, collections
import numpy as np
from scipy.stats import binomtest, norm

R = "/home/qhhu/yushi/proj/results"
OUT = "/home/qhhu/yushi/proj/exp/audit_r2_protocol"
SEEDS = list(range(100100, 100200))
TASKS = ("lift", "stack", "sort")
CONDS = ("nominal", "real_perturb", "hard_perturb")
C3 = {"nominal": "nom", "real_perturb": "real", "hard_perturb": "hard"}

# ------------------------------------------------------------------ load + integrity
cells = {}
problems = []
def add(method, task, cond, succ, steps, src, rec):
    key = (method, task, cond)
    if key in cells:
        problems.append(f"DUPLICATE {key} in {src} and {cells[key]['src']}")
    if rec.get("seeds") != [100100, 100199]:
        problems.append(f"seeds field {rec.get('seeds')} {key} {src}")
    if succ is not None:
        if sorted(succ) != SEEDS:
            problems.append(f"episode seeds != 100100..100199 {key} {src}")
        k = sum(succ.values())
        if k != rec.get("successes") or rec.get("episodes") != 100:
            problems.append(f"successes recompute {k} vs {rec.get('successes')} / episodes {rec.get('episodes')} {key}")
        st = [steps[s] for s in SEEDS if succ[s] and steps[s] is not None]
        if st and rec.get("avg_steps_success") is not None and abs(np.mean(st) - rec["avg_steps_success"]) > 1e-6:
            problems.append(f"avg steps recompute {np.mean(st)} vs {rec['avg_steps_success']} {key}")
    cells[key] = dict(succ=succ, steps=steps, k=rec["successes"], n=rec["episodes"], avg=rec.get("avg_steps_success"),
                      src=os.path.basename(src), rec=rec)

for f in sorted(glob.glob(f"{R}/confirm_baseline_*.json")):
    r = json.load(open(f))
    det = r["episodes_detail"]
    succ = {int(e["seed"]): bool(e["success"]) for e in det}
    steps = {int(e["seed"]): int(e["steps"]) for e in det}
    if len(det) != 100:
        problems.append(f"{f} episodes_detail len {len(det)}")
    add(r["method"], r["task"], r["condition"], succ, steps, f, r)
for r in json.load(open(f"{R}/confirm_teacher.json")):
    fail = set(r["failed_seeds"])
    succ = {s: s not in fail for s in SEEDS}
    add("teacher", r["task"], r["condition"], succ, {s: None for s in SEEDS}, f"{R}/confirm_teacher.json", r)
    # teacher avg steps cannot be recomputed per episode (record has no per-episode steps)
for f in [f"{R}/confirm_{t}.json" for t in TASKS] + [f"{R}/confirm_ablation.json"] + \
         [f"{R}/r2_{t}_confirm.json" for t in TASKS]:
    for r in json.load(open(f)):
        pe = r["per_episode"]
        succ = {int(e["seed"]): bool(e["success"]) for e in pe}
        steps = {int(e["seed"]): int(e["steps"]) for e in pe}
        if any(int(e["steps"]) < 0 for e in pe) or "errored" in r.get("notes", ""):
            problems.append(f"errored episodes {r['method']} {r['task']} {r['condition']}")
        add(r["method"], r["task"], r["condition"], succ, steps, f, r)
        ec = r.get("eval_config", {})
        if isinstance(ec, dict):
            if ec.get("device") != "cpu":
                problems.append(f"device {ec.get('device')} {r['method']} {r['task']} {r['condition']}")

# expected cell set (pre-registration item 3)
EXPECTED = ["rule_based", "rule_based_front", "teacher", "bc", "bc_dagger", "bc_dagger_seed1", "bc_dagger_seed2",
            "bc_dagger_explore", "bc_v2", "bc_dagger_v2", "bc_dagger_v2_seed1"]
missing = [(m, t, c) for m in EXPECTED for t in TASKS for c in CONDS if (m, t, c) not in cells]
methods_present = sorted(set(k[0] for k in cells))

# ------------------------------------------------------------------ stats helpers
def wilson(k, n, z=1.959963984540054):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)

def mcnemar(a, b):
    """a, b: method keys. returns (b_only_A, c_only_B, p exact two-sided)."""
    sa, sb = cells[a]["succ"], cells[b]["succ"]
    x = sum(1 for s in SEEDS if sa[s] and not sb[s])
    y = sum(1 for s in SEEDS if sb[s] and not sa[s])
    p = 1.0 if x + y == 0 else min(1.0, binomtest(min(x, y), x + y, 0.5).pvalue)
    return x, y, p

def newcombe_paired(a, b, z=1.959963984540054):
    """Newcombe (1998) method 10 CI for p_A - p_B, paired."""
    sa, sb = cells[a]["succ"], cells[b]["succ"]
    n = len(SEEDS)
    A = sum(1 for s in SEEDS if sa[s] and sb[s]); B = sum(1 for s in SEEDS if sa[s] and not sb[s])
    C = sum(1 for s in SEEDS if not sa[s] and sb[s]); D = n - A - B - C
    p1, p2 = (A + B) / n, (A + C) / n
    l1, u1 = wilson(A + B, n); l2, u2 = wilson(A + C, n)
    den = (A + B) * (C + D) * (A + C) * (B + D)
    phi = 0.0 if den == 0 else (A * D - B * C) / math.sqrt(den)
    d = p1 - p2
    lo = d - math.sqrt(max(0.0, (p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2))
    hi = d + math.sqrt(max(0.0, (p2 - l2) ** 2 - 2 * phi * (p2 - l2) * (u1 - p1) + (u1 - p1) ** 2))
    return d, lo, hi

def holm(ps):
    m = len(ps)
    order = sorted(range(m), key=lambda i: ps[i])
    adj = [0.0] * m
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * ps[i]))
        adj[i] = run
    return adj

# ------------------------------------------------------------------ table
table = []
for t in TASKS:
    for c in CONDS:
        for m in methods_present:
            if (m, t, c) not in cells:
                continue
            ce = cells[(m, t, c)]
            lo, hi = wilson(ce["k"], ce["n"])
            table.append(dict(method=m, task=t, condition=c, k=ce["k"], n=ce["n"], wilson_lo=lo, wilson_hi=hi,
                              avg_steps_success=ce["avg"], src=ce["src"]))

# ------------------------------------------------------------------ tests
R2 = ["bc_v2", "bc_dagger_v2", "bc_dagger_v2_seed1"]
BASE = ["rule_based", "rule_based_front"]
MATCH_R1 = {"bc_v2": "bc", "bc_dagger_v2": "bc_dagger", "bc_dagger_v2_seed1": "bc_dagger_seed1"}
tests = []
for t in TASKS:
    for c in CONDS:
        for m in R2:
            for b in BASE:
                x, y, p = mcnemar((m, t, c), (b, t, c))
                d, lo, hi = newcombe_paired((m, t, c), (b, t, c))
                tests.append(dict(family="vs_baseline", task=t, condition=c, a=m, b=b, ka=cells[(m, t, c)]["k"],
                                  kb=cells[(b, t, c)]["k"], a_only=x, b_only=y, p=p, diff=d, diff_lo=lo, diff_hi=hi))
        for m, r1 in MATCH_R1.items():
            x, y, p = mcnemar((m, t, c), (r1, t, c))
            d, lo, hi = newcombe_paired((m, t, c), (r1, t, c))
            tests.append(dict(family="vs_round1", task=t, condition=c, a=m, b=r1, ka=cells[(m, t, c)]["k"],
                              kb=cells[(r1, t, c)]["k"], a_only=x, b_only=y, p=p, diff=d, diff_lo=lo, diff_hi=hi))
ps = [x["p"] for x in tests]
for x, h in zip(tests, holm(ps)):
    x["p_holm_all"] = h
for fam in ("vs_baseline", "vs_round1"):
    sub = [x for x in tests if x["family"] == fam]
    for x, h in zip(sub, holm([x["p"] for x in sub])):
        x["p_holm_family"] = h
# supplementary: round-1 DAgger students vs baselines (same Holm treatment, separate family), for context
ctx = []
for t in TASKS:
    for c in CONDS:
        for m in ["bc", "bc_dagger", "bc_dagger_seed1", "bc_dagger_seed2", "bc_dagger_explore"]:
            for b in BASE:
                x, y, p = mcnemar((m, t, c), (b, t, c))
                d, lo, hi = newcombe_paired((m, t, c), (b, t, c))
                ctx.append(dict(family="r1_vs_baseline", task=t, condition=c, a=m, b=b, ka=cells[(m, t, c)]["k"],
                                kb=cells[(b, t, c)]["k"], a_only=x, b_only=y, p=p, diff=d, diff_lo=lo, diff_hi=hi))
for x, h in zip(ctx, holm([x["p"] for x in ctx])):
    x["p_holm_family"] = h

# ------------------------------------------------------------------ seed spread
spread = []
for t in TASKS:
    for c in CONDS:
        r2 = [cells[(m, t, c)]["k"] for m in ("bc_dagger_v2", "bc_dagger_v2_seed1")]
        r1 = [cells[(m, t, c)]["k"] for m in ("bc_dagger", "bc_dagger_seed1", "bc_dagger_seed2")]
        x, y, p = mcnemar(("bc_dagger_v2", t, c), ("bc_dagger_v2_seed1", t, c))
        # recipe-level: per-seed mean success (r2 over 2 runs) - (r1 over 3 runs); paired sign-flip permutation test
        d = np.array([np.mean([cells[(m, t, c)]["succ"][s] for m in ("bc_dagger_v2", "bc_dagger_v2_seed1")]) -
                      np.mean([cells[(m, t, c)]["succ"][s] for m in ("bc_dagger", "bc_dagger_seed1", "bc_dagger_seed2")])
                      for s in SEEDS])
        rng = np.random.default_rng(12345)
        obs = d.mean()
        nz = d[d != 0]
        if len(nz) == 0:
            pperm = 1.0
        else:
            sims = (rng.choice([-1.0, 1.0], size=(200000, len(nz))) * nz).mean(1) * len(nz) / len(d)
            pperm = float((np.abs(sims) >= abs(obs) - 1e-12).mean())
        # bootstrap CI over test seeds for the recipe-level difference
        bs = d[rng.integers(0, len(d), size=(20000, len(d)))].mean(1)
        spread.append(dict(task=t, condition=c, r2_runs=r2, r2_range=max(r2) - min(r2), r2_run_mcnemar_p=p,
                           r2_run_discordant=(x, y), r1_runs=r1, r1_range=max(r1) - min(r1),
                           r1_sd=float(np.std(r1, ddof=1)), r2_mean=float(np.mean(r2)), r1_mean=float(np.mean(r1)),
                           recipe_diff=float(obs) * 100, recipe_diff_ci=(float(np.percentile(bs, 2.5)) * 100,
                                                                       float(np.percentile(bs, 97.5)) * 100),
                           recipe_perm_p=pperm, binom_sd_at_mean=float(math.sqrt(np.mean(r2 + r1) / 100 * (1 - np.mean(r2 + r1) / 100) * 100))))
for x, h in zip(spread, holm([x["recipe_perm_p"] for x in spread])):
    x["recipe_perm_p_holm"] = h

json.dump(dict(problems=problems, missing_cells=missing, methods_present=methods_present, n_cells=len(cells),
               table=table, tests=tests, r1_context_tests=ctx, spread=spread), open(f"{OUT}/confirm_stats.json", "w"), indent=1)

# ------------------------------------------------------------------ print
print("cells loaded:", len(cells), "methods:", methods_present)
print("PROBLEMS:", problems)
print("MISSING pre-registered cells:", missing)
print()
order = ["teacher", "rule_based", "rule_based_front", "bc", "bc_dagger", "bc_dagger_seed1", "bc_dagger_seed2",
         "bc_dagger_explore", "abl_full_ref", "abl_no_wrist", "abl_bc_equal_data", "bc_v2", "bc_dagger_v2", "bc_dagger_v2_seed1"]
for t in TASKS:
    print(f"### {t}")
    print("| method | " + " | ".join(CONDS) + " |")
    print("|---|---|---|---|")
    for m in order:
        if (m, t, "nominal") not in cells:
            continue
        row = []
        for c in CONDS:
            ce = cells[(m, t, c)]
            lo, hi = wilson(ce["k"], ce["n"])
            avg = "–" if ce["avg"] is None else f"{ce['avg']:.1f}"
            row.append(f"{ce['k']}/100 [{lo*100:.0f}–{hi*100:.0f}] ({avg})")
        print(f"| {m} | " + " | ".join(row) + " |")
    print()
print("### tests (round-2 family)")
for x in tests:
    star = "*" if x["p_holm_all"] < 0.05 else ""
    print(f"{x['family']:11s} {x['task']:5s} {C3[x['condition']]:4s} {x['a']:18s} vs {x['b']:16s} {x['ka']:3d} vs {x['kb']:3d} "
          f"({x['a_only']}/{x['b_only']}) p={x['p']:.3g} holm_all={x['p_holm_all']:.3g} holm_fam={x['p_holm_family']:.3g} "
          f"diff={x['diff']*100:+.0f} [{x['diff_lo']*100:+.1f},{x['diff_hi']*100:+.1f}] {star}")
print()
print("### seed spread / recipe-level")
for x in spread:
    print(x)
