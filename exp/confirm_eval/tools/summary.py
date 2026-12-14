"""Confirmatory table (seeds 100100-100199) from results/confirm_*.json, with the round-1 test numbers (100000-100099)
next to it for reference, Wilson 95% CIs, and exact McNemar tests (paired by seed) of every student vs rule_based /
rule_based_front on the confirmatory seeds.   python exp/confirm_eval/tools/summary.py [--md out.md]
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os

R = "/home/qhhu/yushi/proj/results"
TASKS = ("lift", "stack", "sort")
CONDS = ("nominal", "real_perturb", "hard_perturb")
ORDER = ("privileged_expert", "rule_based", "rule_based_front", "bc", "bc_dagger", "bc_dagger_seed1", "bc_dagger_seed2",
         "bc_dagger_explore", "abl_full_ref", "abl_no_wrist", "abl_bc_equal_data")


def load(seed_lo):
    """(method, task, cond) -> dict(k, n, steps, per_seed{seed: success}) for records whose seeds start at seed_lo."""
    out = {}
    for p in sorted(glob.glob(f"{R}/*.json")):
        b = os.path.basename(p)
        if b.startswith(("audit_", "baseline_summary")) or "collisions" in b:
            continue
        try:
            d = json.load(open(p))
        except Exception:
            continue
        for r in (d if isinstance(d, list) else [d]):
            if not isinstance(r, dict) or r.get("seeds") is None or "method" not in r:
                continue
            if list(r["seeds"]) != [seed_lo, seed_lo + 99] or r.get("episodes") != 100:
                continue
            key = (r["method"], r["task"], r["condition"])
            per = None
            if "per_episode" in r:
                per = {e["seed"]: bool(e["success"]) for e in r["per_episode"]}
            elif "episodes_detail" in r:
                per = {e["seed"]: bool(e["success"]) for e in r["episodes_detail"]}
            elif "failed_seeds" in r:
                per = {s: s not in set(r["failed_seeds"]) for s in range(seed_lo, seed_lo + 100)}
            if key in out:
                out[key]["dup"] = out[key].get("dup", 1) + 1
                continue
            out[key] = {"k": r["successes"], "n": r["episodes"], "steps": r.get("avg_steps_success"), "per": per,
                        "src": b}
    return out


def wilson(k, n, z=1.959964):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def mcnemar(a, b):
    """exact two-sided McNemar on paired outcomes dicts; returns (a_only, b_only, p)."""
    s = sorted(set(a) & set(b))
    ao = sum(1 for x in s if a[x] and not b[x])
    bo = sum(1 for x in s if b[x] and not a[x])
    n = ao + bo
    if n == 0:
        return ao, bo, 1.0
    k = min(ao, bo)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n * 2
    return ao, bo, min(1.0, p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", default=None)
    a = ap.parse_args()
    C = load(100100)
    T1 = load(100000)
    lines = []
    P = lines.append
    dups = [k for k, v in C.items() if v.get("dup")]
    P(f"Confirmatory records found: {len(C)} cells; duplicates: {dups if dups else 'none'}")
    for t in TASKS:
        P(f"\n**{t}** — confirmatory k/100 (avg steps of successes) [round-1 test k/100]")
        P("")
        P("| method | nominal | real_perturb | hard_perturb |")
        P("|---|---|---|---|")
        for m in ORDER:
            if not any((m, t, c) in C for c in CONDS):
                continue
            cells = []
            for c in CONDS:
                e = C.get((m, t, c))
                o = T1.get((m, t, c))
                if e is None:
                    cells.append("–")
                    continue
                st = "-" if e["steps"] is None else f"{e['steps']:.1f}"
                cells.append(f"{e['k']}/100 ({st}) [{o['k'] if o else '–'}]")
            P(f"| {m} | " + " | ".join(cells) + " |")
        trio = ("bc_dagger", "bc_dagger_seed1", "bc_dagger_seed2")
        if all((m, t, c) in C for m in trio for c in CONDS):
            P("| *mean of bc_dagger + seed1 + seed2* | " + " | ".join(
                f"{sum(C[(m, t, c)]['k'] for m in trio) / 3:.1f} [{sum(T1[(m, t, c)]['k'] for m in trio) / 3:.1f}]"
                if all((m, t, c) in T1 for m in trio) else f"{sum(C[(m, t, c)]['k'] for m in trio) / 3:.1f}"
                for c in CONDS) + " |")
    P("\n**Paired exact McNemar tests on the confirmatory seeds (student vs baseline; A-only/B-only, p)**\n")
    P("| task | condition | student | k | vs rule_based | vs rule_based_front |")
    P("|---|---|---|---|---|---|")
    for t in TASKS:
        for c in CONDS:
            for m in ("bc", "bc_dagger", "bc_dagger_seed1", "bc_dagger_seed2", "bc_dagger_explore"):
                e = C.get((m, t, c))
                if e is None or e["per"] is None:
                    continue
                cols = []
                for bname in ("rule_based", "rule_based_front"):
                    b = C.get((bname, t, c))
                    if b is None or b["per"] is None:
                        cols.append("–")
                        continue
                    ao, bo, p = mcnemar(e["per"], b["per"])
                    cols.append(f"{e['k']} vs {b['k']} ({ao}/{bo}, p={p:.2g})")
                P(f"| {t} | {c} | {m} | {e['k']} | " + " | ".join(cols) + " |")
    txt = "\n".join(lines)
    print(txt)
    if a.md:
        open(a.md, "w").write(txt + "\n")


if __name__ == "__main__":
    main()
