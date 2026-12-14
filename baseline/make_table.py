"""Collect proj/results/baseline_<method>_<task>_<condition>.json into a markdown table and a compact combined
record list proj/results/baseline_summary.json (SPEC schema, without per-episode details)."""
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(os.path.dirname(HERE), "results")
METHODS = ["rule_based", "rule_based_front"]
TASKS = ["lift", "stack", "sort"]
CONDS = ["nominal", "real_perturb", "hard_perturb"]


def load():
    recs = {}
    for m in METHODS:
        for t in TASKS:
            for c in CONDS:
                p = os.path.join(RES, f"baseline_{m}_{t}_{c}.json")
                if os.path.exists(p):
                    recs[(m, t, c)] = json.load(open(p))
    return recs


def compact(r):
    keep = ["method", "task", "condition", "seeds", "episodes", "successes", "success_rate", "avg_steps_success",
            "avg_steps_all", "failure_breakdown", "front_perception_err_cm", "wrist_refine_err_cm", "train_info",
            "notes"]
    out = {k: r.get(k) for k in keep}
    eps = r.get("episodes_detail", [])
    out["retried_episodes"] = sum(1 for e in eps if any(v > 1 for v in e.get("attempts", {}).values()))
    out["failed_seeds"] = [e["seed"] for e in eps if not e["success"]]
    return out


def main():
    recs = load()
    lines = ["| method | task | condition | success | avg steps (succ) | failure breakdown | front-cam err cm (med/p90) |",
             "|---|---|---|---|---|---|---|"]
    for c in CONDS:
        for m in METHODS:
            for t in TASKS:
                r = recs.get((m, t, c))
                if r is None:
                    continue
                fb = {k: v for k, v in r["failure_breakdown"].items() if k != "success"}
                fe = r["front_perception_err_cm"]
                st = r["avg_steps_success"]
                lines.append(f"| {m} | {t} | {c} | {r['successes']}/{r['episodes']} | "
                             f"{'-' if st is None else f'{st:.0f}'} | {fb if fb else '-'} | "
                             f"{fe['median']:.2f} / {fe['p90']:.2f} |")
    table = "\n".join(lines)
    print(table)
    with open(os.path.join(RES, "baseline_summary.json"), "w") as f:
        json.dump([compact(r) for r in recs.values()], f, indent=1)
    return table


if __name__ == "__main__":
    main()
