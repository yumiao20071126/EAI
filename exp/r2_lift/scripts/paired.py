"""Paired comparisons on the confirmatory seeds 100100-100199 (lift): exact McNemar (two-sided binomial on discordant
pairs) between the r2_lift models and the other confirmatory records (read-only; information for the report).
Usage: python exp/r2_lift/scripts/paired.py > exp/r2_lift/paired_confirm.md"""
import glob
import json
from math import comb

R = "/home/qhhu/yushi/proj/results/"


def load():
    out = {}
    for f in sorted(glob.glob(R + "confirm_*.json")) + [R + "r2_lift_confirm.json"]:
        d = json.load(open(f))
        for r in (d if isinstance(d, list) else [d]):
            if r.get("task") != "lift" or r.get("seeds") != [100100, 100199]:
                continue
            eps = r.get("per_episode") or r.get("episodes_detail")
            if not eps:
                continue
            out[(r["method"], r["condition"])] = ({e["seed"]: bool(e["success"]) for e in eps}, r, f.split("/")[-1])
    return out


def mcnemar(a, b):
    """two-sided exact McNemar p; a, b: dict seed -> success (same seeds)."""
    assert set(a) == set(b)
    n10 = sum(a[s] and not b[s] for s in a)
    n01 = sum(b[s] and not a[s] for s in a)
    n = n10 + n01
    if n == 0:
        return 1.0, n10, n01
    k = min(n10, n01)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
    return p, n10, n01


if __name__ == "__main__":
    D = load()
    ours = ["bc_dagger_v2", "bc_dagger_v2_seed1", "bc_v2"]
    others = ["rule_based", "rule_based_front", "bc_dagger", "bc_dagger_seed1", "bc_dagger_seed2", "bc_dagger_explore",
              "bc", "abl_full_ref", "abl_bc_equal_data"]
    print("| A (r2_lift) | condition | A k/100 | B | B k/100 | A-only / B-only | exact McNemar p |")
    print("|---|---|---|---|---|---|---|")
    for a in ours:
        for c in ("nominal", "real_perturb", "hard_perturb"):
            if (a, c) not in D:
                continue
            sa = D[(a, c)][0]
            for b in others:
                if (b, c) not in D or (a == "bc_v2" and b not in ("bc", "rule_based", "rule_based_front", "abl_bc_equal_data")):
                    continue
                sb = D[(b, c)][0]
                p, n10, n01 = mcnemar(sa, sb)
                print(f"| {a} | {c} | {sum(sa.values())} | {b} | {sum(sb.values())} | {n10} / {n01} | {p:.3g} |")
    # mean of the two round-2 DAgger seeds
    print()
    for c in ("nominal", "real_perturb", "hard_perturb"):
        ks = [sum(D[(m, c)][0].values()) for m in ("bc_dagger_v2", "bc_dagger_v2_seed1") if (m, c) in D]
        r1 = [sum(D[(m, c)][0].values()) for m in ("bc_dagger", "bc_dagger_seed1", "bc_dagger_seed2") if (m, c) in D]
        print(f"{c}: round-2 bc_dagger_v2 seeds {ks} mean {sum(ks) / len(ks):.1f}; round-1 bc_dagger seeds {r1} "
              f"mean {sum(r1) / max(1, len(r1)):.1f}")
