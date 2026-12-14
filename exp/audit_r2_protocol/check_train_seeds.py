"""Extract every training-collection config of the round-2 runs (collect_summary.json) and check seeds/perturb/expert."""
import json, glob, os
ROOT = "/home/qhhu/yushi/proj/exp"
rows = []
for p in sorted(glob.glob(f"{ROOT}/r2_*/**/collect_summary*.json", recursive=True) + glob.glob(f"{ROOT}/r2_sort/seed*/collect_summaries/*.json") + glob.glob(f"{ROOT}/teacher_v2/ab_*/data/iter*/collect_summary.json")):
    d = json.load(open(p)); c = d.get("config", {})
    s0, n = c.get("seed_start"), c.get("num_episodes")
    rows.append((os.path.relpath(p, ROOT), s0, s0 + n - 1 if s0 is not None else None, c.get("actor"), c.get("beta"),
                 c.get("expert_variant"), c.get("perturb"), d.get("episodes"), d.get("errors")))
seen = {}
bad = []
for r in rows:
    print(r)
    p, a, b = r[0], r[1], r[2]
    if b is None or b >= 50000 or a < 0:
        bad.append(("range", r))
    if r[6] not in ("mix", "none", "real", "nominal", "real_perturb"):
        bad.append(("perturb", r))
# overlaps within each agent (dedupe r2_lift data_summaries copies of the same file)
by_agent = {}
for r in rows:
    agent = r[0].split("/")[0] + ("/" + r[0].split("/")[1] if r[0].startswith("teacher_v2") else "")
    key = (r[1], r[2])
    by_agent.setdefault(r[0].split("/")[0], set()).add(key)
for agent, ivs in by_agent.items():
    ivs = sorted(ivs)
    for i in range(len(ivs) - 1):
        if ivs[i][1] >= ivs[i + 1][0]:
            print("OVERLAP", agent, ivs[i], ivs[i + 1])
    print(agent, "n_blocks", len(ivs), "min", ivs[0][0], "max", max(b for _, b in ivs))
print("BAD:", bad)
